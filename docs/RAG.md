# Private RAG: ask a cloud model about local documents

The firewall can index your documents locally and answer questions about them
with a cloud model, without the cloud model ever seeing an original name,
email, phone number, account or address.

```
documents --index--> ~/.forgelm/rag/<index>/   (raw text, stays on this machine)
question  --retrieve top k--> question + chunks
          --redact with ONE mapping--> [NAME_1] ... [EMAIL_2] ...  --> cloud model
answer    <--restore locally-- "Ask [NAME_1] at [EMAIL_2]"
```

## Use it

```bash
# index documents (JSON, or multipart files: PDF, DOCX, PPTX, XLSX, text, images, zip)
curl -s localhost:8080/v1/rag/index -d '{"index":"support","documents":[
  {"id":"t1","text":"Ticket 4417: Priya Sharma (priya@acme.com) reports a late delivery."}]}'
curl -s -F index=support -F files=@handbook.pdf localhost:8080/v1/rag/index

# ask (the upstream is UPSTREAM_BASE_URL, OpenAI-compatible)
curl -s localhost:8080/v1/rag/query -H 'Authorization: Bearer sk-...' \
  -d '{"index":"support","question":"Who reported ticket 4417 and how do I reach them?",
       "k":5,"style":"placeholder"}'
# -> {"answer":"Priya Sharma reported it; reach her at priya@acme.com.",
#     "sources":[{"doc_id":"t1",...}], "x_firewall":{"entities_redacted":3,...}}

curl -s localhost:8080/v1/rag/indexes
curl -s -X DELETE localhost:8080/v1/rag/index/support
```

Options: `retrieval` = `bm25` (default without an embedder), `dense`, or
`hybrid` (reciprocal rank fusion of both); `style` = `placeholder` or
`pseudonym` (realistic substitutes, often better answers); `session_id` keeps
one mapping across several questions; `policy` works exactly as for chat
(profiles, allowlists, block rules).

Dense retrieval is optional: `pip install transformers torch` and set
`FORGELM_RAG_EMBEDDER=bge-small` (BAAI/bge-small-en-v1.5, MIT, runs on CPU).

## What keeps it private

- One redaction session covers the question and every retrieved chunk, so the
  same person gets the same stand-in everywhere.
- A value found in one chunk is masked in every other chunk of the request,
  even where the detector missed it, and so are the first and last names of a
  detected person ("priya" alone is masked once "Priya Sharma" was found).
- Unambiguous variants share one stand-in: "Priya Sharma", "P. Sharma",
  "Ms Sharma", "Sharma, Priya" and "priya". If a surname fits two people, the
  variant keeps its own stand-in instead of guessing.
- Paraphrased placeholders in the answer ("NAME_1", "[name 1]") are restored.
- The index stores raw text with 0700 directories and 0600 files: it never
  leaves the machine, but anyone with read access to it can read your
  documents, exactly as with the originals.
- The audit log records retrieval events as hashes only.

Evaluation (leakage, retrieval quality, and the accuracy cost of redaction):
[results/rag.md](../results/rag.md).
