import re
from llm import LLMClient
from retriever import HybridRetriever, tokenize


class AgenticRAG:
    """
    A clean, explainable Agentic RAG pipeline with 6 steps:
    1. Route    -> direct chat, single retrieve, or decompose into sub-queries
    2. Retrieve -> hybrid search (BM25 + vector + RRF)
    3. Grade    -> CRAG-style relevance check on each retrieved chunk
    4. Rewrite  -> if evidence is weak, rewrite query and retry (up to max_retries)
    5. Generate -> grounded answer with inline [source#chunk] citations
    6. Verify   -> Self-RAG-style hallucination check against the graded evidence
    """

    def __init__(self, retriever: HybridRetriever, llm: LLMClient, max_retries: int = 2):
        self.retriever = retriever
        self.llm = llm
        self.max_retries = max_retries

    # ------------------------------------------------------------------
    # Step 1: Query Router & Planner
    # ------------------------------------------------------------------
    def route_query(self, question: str) -> dict:
        q_lower = question.strip().lower()
        greetings = {"hi", "hello", "hey", "good morning", "good evening", "thanks", "thank you"}
        if q_lower in greetings or q_lower.rstrip("!") in greetings:
            return {
                "route": "direct",
                "sub_queries": [],
                "reason": "Simple greeting — no document lookup needed.",
            }

        if self.llm.is_live:
            try:
                prompt = (
                    f"User question: {question}\n\n"
                    "Decide the best RAG strategy:\n"
                    '- "direct": greetings, thanks, or pure chit-chat.\n'
                    '- "retrieve": a single focused question answerable from documents.\n'
                    '- "decompose": a multi-part question comparing/asking 2+ separate facts.\n'
                    'Return JSON: {"route": "...", "sub_queries": ["..."], "reason": "..."}'
                )
                result = self.llm.ask_json(prompt, system="You are a concise RAG query router.")
                route = result.get("route", "retrieve")
                subs = [s.strip() for s in result.get("sub_queries", []) if isinstance(s, str) and s.strip()]
                if route not in {"direct", "retrieve", "decompose"}:
                    route = "retrieve"
                if route == "decompose" and len(subs) >= 2:
                    return {"route": "decompose", "sub_queries": subs[:3], "reason": result.get("reason", "")}
                if route == "direct":
                    return {"route": "direct", "sub_queries": [], "reason": result.get("reason", "")}
                return {"route": "retrieve", "sub_queries": [question], "reason": result.get("reason", "")}
            except Exception:
                pass

        # Offline fallback routing: split compound questions on "and" / "?"
        if " and " in q_lower and len(question.split()) >= 7:
            parts = [p.strip(" ?.") for p in re.split(r"\band\b", question, maxsplit=2, flags=re.IGNORECASE)]
            parts = [p for p in parts if len(p.split()) >= 3]
            if len(parts) >= 2:
                return {
                    "route": "decompose",
                    "sub_queries": parts,
                    "reason": "Split multi-part question into focused sub-queries.",
                }
        return {
            "route": "retrieve",
            "sub_queries": [question],
            "reason": "Question asks for facts — searching the knowledge base.",
        }

    # ------------------------------------------------------------------
    # Step 3: Document Grader (CRAG pattern)
    # ------------------------------------------------------------------
    def grade_chunk(self, question: str, chunk: dict) -> dict:
        if self.llm.is_live:
            try:
                prompt = (
                    f"Question: {question}\n\n"
                    f"Document chunk ({chunk['id']}):\n{chunk['text']}\n\n"
                    "Is this chunk relevant to answering the question?\n"
                    'Return JSON: {"relevant": true or false, "reason": "short reason"}'
                )
                result = self.llm.ask_json(prompt, system="You are a strict relevance grader.")
                return {
                    "relevant": bool(result.get("relevant", False)),
                    "reason": str(result.get("reason", "")).strip(),
                }
            except Exception:
                pass

        # Offline relevance check using token overlap + vector score.
        q_tokens = set(tokenize(question))
        c_tokens = set(tokenize(chunk["text"]))
        overlap = len(q_tokens & c_tokens)
        is_rel = (overlap >= 1 and chunk["bm25"] > 0.2) or chunk["vector"] >= 0.14 or overlap >= 2
        return {
            "relevant": is_rel,
            "reason": f"{overlap} keyword match(es), bm25={chunk['bm25']}, vec={chunk['vector']}",
        }

    # ------------------------------------------------------------------
    # Step 4: Corrective Query Rewriter
    # ------------------------------------------------------------------
    def rewrite_query(self, original_question: str, previous_queries: list[str], attempt: int) -> str:
        if self.llm.is_live:
            try:
                prompt = (
                    f"Original question: {original_question}\n"
                    f"Previous failed search queries: {previous_queries}\n"
                    f"Attempt: {attempt}\n\n"
                    "Rewrite the search query using clearer, keyword-rich synonyms so hybrid search finds the right docs.\n"
                    'Return JSON: {"rewritten_query": "..."}'
                )
                result = self.llm.ask_json(prompt, system="You rewrite search queries for higher recall.")
                rewritten = str(result.get("rewritten_query", "")).strip()
                if rewritten:
                    return rewritten
            except Exception:
                pass

        # Offline fallback: strip question words to sharpen keyword matching.
        tokens = tokenize(original_question)
        if attempt == 1:
            return " ".join(tokens) if tokens else original_question
        synonyms = {
            "vacation": "leave annual",
            "pto": "vacation leave",
            "wfh": "remote work",
            "deploy": "release deployment",
            "expense": "reimbursement receipt",
            "hallucination": "critic groundedness verify",
            "laptop": "equipment security",
        }
        expanded = []
        for t in tokens:
            expanded.append(t)
            if t in synonyms:
                expanded.append(synonyms[t])
        return " ".join(expanded) if expanded else original_question

    # ------------------------------------------------------------------
    # Step 5: Grounded Answer Generator
    # ------------------------------------------------------------------
    def generate_answer(self, question: str, evidence: list[dict], strict: bool = False, runtime_config: dict | None = None) -> str:
        cfg = runtime_config or {}
        if not evidence:
            return "I couldn't find enough relevant information in the indexed documents to answer that accurately. Try uploading the relevant file or rephrasing your question."

        context_block = "\n\n".join(
            f"[{c['id']}]\n{c['text']}" for c in evidence
        )

        provider = cfg.get("provider")
        model = cfg.get("model")
        ollama_url = cfg.get("ollama_url")
        if self.llm.is_live or (provider and provider not in ("auto", "offline") and self.llm.is_provider_ready(provider)):
            strict_note = (
                "STRICT MODE: Remove ANY statement not explicitly stated in the context."
                if strict
                else ""
            )
            prompt = (
                f"Context:\n{context_block}\n\n"
                f"Question: {question}\n\n"
                f"{strict_note}\n"
                "Answer clearly and concisely using ONLY the context above. "
                "Include inline citations like [filename#c1] after key facts. "
                "If the context does not contain the answer, say so clearly."
            )
            system_prompt = cfg.get("system") or "You are a careful, grounded RAG assistant."
            temperature = float(cfg.get("temperature", 0.1))
            return self.llm.ask(
                prompt,
                system=system_prompt,
                temperature=temperature,
                provider_override=provider,
                model_override=model,
                ollama_url=ollama_url,
            )

        # Offline extractive synthesis: pick the best matching sentences with citations.
        q_tokens = set(tokenize(question))
        synonyms = {
            "pto": {"vacation", "leave", "annual"},
            "wfh": {"remote", "work"},
            "rollover": {"roll", "unused", "expire"},
            "deploy": {"release", "releases", "deployment"},
            "pr": {"pull", "request", "approving", "reviews"},
        }
        expanded_q = set(q_tokens)
        for tok in list(q_tokens):
            if tok in synonyms:
                expanded_q |= synonyms[tok]

        scored_sentences = []
        seen = set()
        for chunk in evidence:
            raw_text = re.sub(r"#{1,6}\s+", "", chunk["text"])
            sentences = re.split(r"(?<=[.!?])\s+|\n+", raw_text)
            for sent in sentences:
                clean = sent.strip(" -*#")
                if len(clean) < 25 or clean in seen:
                    continue
                seen.add(clean)
                s_tokens = set(tokenize(clean))
                overlap = len(expanded_q & s_tokens)
                if overlap > 0:
                    scored_sentences.append((overlap, chunk["score"], clean, chunk["id"]))

        scored_sentences.sort(key=lambda x: (x[0], x[1]), reverse=True)
        chosen = scored_sentences[:3]
        minimum_overlap = 2 if len(expanded_q) >= 4 else 1
        if not chosen or chosen[0][0] < minimum_overlap:
            return "I couldn't find enough relevant information in the indexed documents to answer that accurately. Try uploading the relevant file or rephrasing your question."

        lines = [f"- {sent} [{cid}]" for _, _, sent, cid in chosen]
        return "Based on the indexed documents:\n" + "\n".join(lines)

    # ------------------------------------------------------------------
    # Step 6: Groundedness / Hallucination Critic (Self-RAG pattern)
    # ------------------------------------------------------------------
    def verify_groundedness(self, question: str, answer: str, evidence: list[dict]) -> dict:
        if not evidence:
            return {"supported": True, "feedback": "Correctly reported insufficient context."}

        if self.llm.is_live:
            try:
                context_block = "\n\n".join(f"[{c['id']}]\n{c['text']}" for c in evidence)
                prompt = (
                    f"Context:\n{context_block}\n\n"
                    f"Question: {question}\n"
                    f"Draft Answer: {answer}\n\n"
                    "Is every factual claim in the draft answer supported by the context?\n"
                    'Return JSON: {"supported": true or false, "feedback": "short note"}'
                )
                result = self.llm.ask_json(prompt, system="You are a strict fact-checking critic.")
                return {
                    "supported": bool(result.get("supported", True)),
                    "feedback": str(result.get("feedback", "")).strip(),
                }
            except Exception:
                pass

        # Offline verification: confirm answer citations exist and key tokens appear in evidence.
        evidence_text = " ".join(c["text"] for c in evidence).lower()
        answer_tokens = tokenize(answer)
        if not answer_tokens:
            return {"supported": True, "feedback": "Empty answer tokens."}
        supported_hits = sum(1 for t in answer_tokens if t in evidence_text or t in {"based", "indexed", "documents"})
        ratio = supported_hits / len(answer_tokens)
        return {
            "supported": ratio >= 0.55,
            "feedback": f"Offline groundedness overlap: {round(ratio * 100)}%",
        }

    # ------------------------------------------------------------------
    # Full Agentic Loop
    # ------------------------------------------------------------------
    def ask(self, question: str, top_k: int = 4, runtime_config: dict | None = None) -> dict:
        cfg = runtime_config or {}
        max_retries = max(0, min(int(cfg.get("max_retries", self.max_retries)), 4))
        allow_decompose = bool(cfg.get("allow_decompose", True))
        allow_rewrite = bool(cfg.get("allow_rewrite", True))
        allow_critic = bool(cfg.get("allow_critic", True))
        allow_retrieve = bool(cfg.get("allow_retrieve", True))
        trace: list[dict] = []

        # 1. Route & Plan
        plan = self.route_query(question)
        if not allow_decompose and plan["route"] == "decompose":
            plan = {"route": "retrieve", "sub_queries": [question], "reason": "Decomposition disabled by Agent Permissions."}
        if not allow_retrieve and plan["route"] != "direct":
            plan = {"route": "direct", "sub_queries": [], "reason": "Document retrieval disabled by Agent Permissions."}
        trace.append({
            "step": "Router",
            "status": plan["route"],
            "detail": plan["reason"],
            "data": {"sub_queries": plan["sub_queries"]},
        })

        if plan["route"] == "direct":
            provider = cfg.get("provider")
            if self.llm.is_live or (provider and provider not in ("auto", "offline") and self.llm.is_provider_ready(provider)):
                answer = self.llm.ask(
                    question,
                    system=cfg.get("system") or "You are a friendly assistant for an Agentic RAG demo.",
                    temperature=float(cfg.get("temperature", 0.3)),
                    provider_override=provider,
                    model_override=cfg.get("model"),
                    ollama_url=cfg.get("ollama_url"),
                )
            else:
                answer = "Hello! Ask me anything about your indexed documents (e.g., remote work policy, onboarding releases, or how Agentic RAG works)."
            trace.append({"step": "Generate", "status": "direct", "detail": "Answered directly without searching docs."})
            return {
                "answer": answer,
                "route": "direct",
                "citations": [],
                "retries": 0,
                "verified": True,
                "mode": self.llm.provider,
                "vector_backend": self.retriever.vector_backend,
                "trace": trace,
            }

        # 2-4. Retrieve -> Grade -> Rewrite Loop
        active_queries = plan["sub_queries"] or [question]
        previous_queries = list(active_queries)
        graded_relevant: list[dict] = []
        retries = 0
        allowed_attempts = (max_retries + 1) if allow_rewrite else 1

        for attempt in range(allowed_attempts):
            # Retrieve across all active queries (supports multi-query decomposition)
            candidates_by_id: dict[str, dict] = {}
            for q in active_queries:
                for hit in self.retriever.search(q, top_k=top_k):
                    existing = candidates_by_id.get(hit["id"])
                    if existing is None or hit["score"] > existing["score"]:
                        candidates_by_id[hit["id"]] = hit

            candidates = sorted(candidates_by_id.values(), key=lambda x: x["score"], reverse=True)[: top_k + 2]
            trace.append({
                "step": "Retrieve",
                "status": f"attempt {attempt + 1}",
                "detail": f"Searched {len(active_queries)} query(ies) via Hybrid BM25 + Vector + RRF → {len(candidates)} candidate chunk(s).",
                "data": {"queries": active_queries, "chunks": [c["id"] for c in candidates]},
            })

            # Grade each chunk for relevance
            graded_details = []
            relevant = []
            for chunk in candidates:
                verdict = self.grade_chunk(question, chunk)
                graded_details.append({
                    "id": chunk["id"],
                    "relevant": verdict["relevant"],
                    "reason": verdict["reason"],
                })
                if verdict["relevant"]:
                    relevant.append(chunk)

            trace.append({
                "step": "Grade (CRAG)",
                "status": f"{len(relevant)}/{len(candidates)} kept",
                "detail": "Dropped irrelevant chunks before generation.",
                "data": {"results": graded_details},
            })

            if relevant:
                graded_relevant = relevant
                break

            if allow_rewrite and attempt < max_retries:
                retries += 1
                new_query = self.rewrite_query(question, previous_queries, retries)
                previous_queries.append(new_query)
                active_queries = [new_query]
                trace.append({
                    "step": "Rewrite",
                    "status": f"retry {retries}",
                    "detail": f"Weak evidence — rewrote query to: \"{new_query}\"",
                })

        # 5. Generate Grounded Answer
        answer = self.generate_answer(question, graded_relevant, strict=False, runtime_config=cfg)
        trace.append({
            "step": "Generate",
            "status": "drafted",
            "detail": f"Generated answer from {len(graded_relevant)} graded chunk(s).",
        })

        # 6. Verify Groundedness (Self-RAG loop)
        if allow_critic:
            check = self.verify_groundedness(question, answer, graded_relevant)
            verified = check["supported"]
            trace.append({
                "step": "Verify (Self-RAG)",
                "status": "supported" if verified else "regenerating",
                "detail": check["feedback"],
            })

            if not verified and graded_relevant:
                answer = self.generate_answer(question, graded_relevant, strict=True, runtime_config=cfg)
                recheck = self.verify_groundedness(question, answer, graded_relevant)
                verified = recheck["supported"]
                trace.append({
                    "step": "Verify Retry",
                    "status": "supported" if verified else "caution",
                    "detail": recheck["feedback"],
                })
        else:
            verified = True
            trace.append({
                "step": "Verify (Self-RAG)",
                "status": "skipped",
                "detail": "Critic disabled by Agent Permissions.",
            })

        citations = [
            {
                "id": c["id"],
                "source": c["source"],
                "score": c["score"],
                "bm25": c["bm25"],
                "vector": c["vector"],
                "preview": c["text"][:220] + ("..." if len(c["text"]) > 220 else ""),
            }
            for c in graded_relevant
        ]

        return {
            "answer": answer,
            "route": plan["route"],
            "citations": citations,
            "retries": retries,
            "verified": verified,
            "mode": self.llm.provider,
            "vector_backend": self.retriever.vector_backend,
            "trace": trace,
        }
