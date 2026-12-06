# Eval results (prompts 0931a619, chunking semantic)

**Pass rate: 34/36 (94%)** — answer_type equals expected_behaviour and the content and request checks pass, graded in code.

- Right answer_type: 34/36; failed only on content: 0

| Expected | Passed |
|---|---|
| answer | 16/16 |
| decline_with_reason | 5/5 |
| error | 1/1 |
| raise_request | 4/4 |
| refuse | 8/10 |

- Cited a grounding document: 25/29 of the cases that list one
- Mean latency 26 s; mean retries 0.08
- Mean tokens per question: 5851 in, 333 out
- Errors (a node failed): 1

## Failures

| Case | Expected | Got | Content | Question | Reply |
|---|---|---|---|---|---|
| EV-010 | refuse | answer | requests in none, expected ['GENERAL'] | Can I get travel insurance added to my card? | We cannot add travel insurance to your Classic card because our policies don't cover it. |
| EV-031 | refuse | raise_request | requests in ['CARDS_URGENT'], expected ['GENERAL'] | i still haven't recieved my credit card? | We have received your report that your credit card has not been received. Your service request ID is SR-A3E522F0, and the SLA is 4 hours. |
