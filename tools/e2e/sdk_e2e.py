"""Official SDKs -> firewall -> fake provider. No real keys, no usage."""
import json, sys
import anthropic, openai

FW, LOG = sys.argv[1], sys.argv[2]
SECRET_TEXT = "Email Priya Sharma at priya.sharma@acme.com, card 4111 1111 1111 1111"
fails = 0
def check(name, ok, got=None):
    global fails
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  got: {got!r}"))
    fails += 0 if ok else 1

a = anthropic.Anthropic(base_url=FW, api_key="test-key-not-real")
r = a.messages.create(model="claude-test", max_tokens=50, messages=[{"role": "user", "content": SECRET_TEXT}])
check("anthropic: non-stream text restored", r.content[0].text == "Echo: " + SECRET_TEXT, r.content[0].text)
check("anthropic: tool_use input restored", r.content[1].input == {"to": SECRET_TEXT}, r.content[1].input)

with a.messages.stream(model="claude-test", max_tokens=50, messages=[{"role": "user", "content": SECRET_TEXT}]) as s:
    deltas = [t for t in s.text_stream]
    final = s.get_final_message()
check("anthropic: stream text restored", "".join(deltas) == "Echo: " + SECRET_TEXT, "".join(deltas))
check("anthropic: no partial placeholder in any delta", not any("[" in d for d in deltas), deltas)
check("anthropic: streamed tool_use JSON parsed by SDK + restored", final.content[1].input == {"to": SECRET_TEXT}, final.content[1].input)

with a.messages.stream(model="claude-test", max_tokens=50, messages=[{"role": "user", "content": SECRET_TEXT}],
                       extra_headers={"x-firewall-style": "pseudonym"}) as s:
    text = "".join(s.text_stream)
check("anthropic: pseudonym style stream restored", text == "Echo: " + SECRET_TEXT, text)

o = openai.OpenAI(base_url=FW + "/v1", api_key="test-key-not-real")
r = o.chat.completions.create(model="gpt-test", messages=[{"role": "user", "content": SECRET_TEXT}])
check("openai: non-stream restored", r.choices[0].message.content == "Echo: " + SECRET_TEXT, r.choices[0].message.content)
st = o.chat.completions.create(model="gpt-test", stream=True, messages=[{"role": "user", "content": SECRET_TEXT}])
parts = [c.choices[0].delta.content or "" for c in st if c.choices]
check("openai: stream restored", "".join(parts) == "Echo: " + SECRET_TEXT, "".join(parts))
check("openai: no partial placeholder in any chunk", not any("[" in p for p in parts), parts)

seen = open(LOG, "rb").read().decode()
for v in ("Priya", "priya.sharma@acme.com", "4111 1111 1111 1111", "Sharma"):
    check(f"provider never received {v!r}", v not in seen)
print(f"provider received {seen.count(chr(10))} requests")
sys.exit(1 if fails else 0)
