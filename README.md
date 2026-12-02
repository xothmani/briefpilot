# BriefPilot

BriefPilot is an AI agent for a company that organises turnkey corporate seminars in privatised
properties in France. It reads an incoming client request (a free text email), extracts the brief,
selects up to three venues, prices them and writes a proposal draft. A human approves, edits or
rejects every draft. Nothing is ever sent automatically.

**All data in this repository is fictional demo data**: companies, contacts, venues, prices and
availability are invented.

![BriefPilot operator page: original email, extracted brief, venues priced by code, draft](docs/screenshot.png)

*The operator page in DEMO mode, on demo request 1. The screenshot was taken from the running app.*

## How it works

1. **Extraction from the document.** The incoming email is read by an LLM with structured output
   and turned into a `SeminarBrief`: company, contact, group size, dates, region, budget,
   activities, meeting room, language. The output is validated in code. A value that is not in
   the email stays empty and is listed as missing, and a contact name, email or company that does
   not literally appear in the text is dropped. Invalid output is retried once, then the request
   ends in status "Erreur".
2. **Rules in code.** Routing, venue filters, prices and statuses are plain Python. The LLM
   never computes a price and never decides availability.
3. **Draft.** The LLM writes the prose with placeholders. Code fills them with the names and
   amounts it computed, then `verify` checks the result (amounts, recipient, forbidden words).
4. **Human validation.** Nothing leaves the system on its own. An operator reviews the extracted
   brief next to the original email, can correct any field, remove or add a venue, regenerate the
   draft with an instruction, and edit the text. Only a click on "Approuver" creates a draft (an
   `.eml` file, or a Gmail draft), and `verify` runs again on the edited text before that.

## Run it in 3 commands

Python 3.11 or newer is required. No account and no `.env` file are needed: without configuration
the project runs in DEMO mode (local files, rule based FakeLLM).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn briefpilot.main:app
```

Then open http://127.0.0.1:8000, pick one of the 15 demo requests in the selector, click
"Analyser la demande", review the draft and click "Approuver". The approved draft appears as an
`.eml` file in `data/outbox/`.

Other useful commands:

```bash
python -m pytest                      # the full offline test suite
python scripts/run_eval.py --fake     # evaluation on the 15 demo requests, offline
python scripts/run_eval.py            # same evaluation on the real Gemini API
python scripts/diagnose_gemini.py     # four test calls on GEMINI_MODEL, with the full error of each
python scripts/reset_demo.py          # empty data/runtime and data/outbox (asks first; --yes skips the question)
```

## Architecture

```mermaid
flowchart TD
    A[Client request, free text] --> B[extract: LLM, structured output, validated in code]
    B -->|invalid twice| S
    B --> C{route: code}
    C -->|out of scope| G
    C -->|missing info| G
    C -->|complete| D[match: code filters the venues]
    D -->|no venue, even after relaxing the region| S
    D --> E[rank: LLM orders the candidates, code validates]
    E --> F[price: code]
    F --> G[draft: LLM writes prose with placeholders, code injects names and numbers]
    K[(Knowledge: local markdown or Notion)] -.-> G
    G --> V[verify: code checks the draft]
    V --> S[save: status set, waits for a human]
    S --> H{Human decision}
    H -->|Approve, with or without edits| O[Outbox creates a draft: .eml file or Gmail draft]
    H -->|Reject| R[Status Rejetée, no draft]
```

The flow is a LangGraph state graph that ends at `save`. Approval is a separate API call.

| Layer | Default (DEMO mode) | Used when configured |
| --- | --- | --- |
| LLM | `FakeLLM`, deterministic and rule based | `GeminiClient` when `GEMINI_API_KEY` is set |
| Store | `LocalStore`, JSON files in `data/runtime/` | `AirtableStore` when `AIRTABLE_TOKEN` and `AIRTABLE_BASE_ID` are set |
| Outbox | `FileOutbox`, `.eml` files in `data/outbox/` | `GmailDraftOutbox` when `GMAIL_ADDRESS` and `GMAIL_APP_PASSWORD` are set |
| Knowledge | `LocalKnowledge`, `data/knowledge/*.md` | `NotionKnowledge` when `NOTION_TOKEN` and `NOTION_PAGE_ID` are set |

`GET /health` reports which implementation is active for each layer. Every variable is described
in `.env.example`.

### Project layout

```
briefpilot/
  config.py        settings from environment variables
  models.py        Pydantic models: SeminarBrief, Venue, Candidate, Proposal, LogEvent
  rules.py         business rules: validation, routing, filters, prices, ranking validation
  extraction.py    extract step with its single retry
  ranking.py       rank step with its price ascending fallback
  drafting.py      placeholder values, filling and the verify checks
  graph.py         the LangGraph flow, one LogEvent per node
  service.py       Pipeline: run the flow, approve, reject, metrics, health
  api.py           FastAPI endpoints and the server-rendered page
  llm/             FakeLLM and GeminiClient
  store/           LocalStore and AirtableStore
  outbox/          FileOutbox and GmailDraftOutbox
  knowledge/       LocalKnowledge and NotionKnowledge
data/              venues.json, requests.json, knowledge/*.md
scripts/           run_eval.py, diagnose_gemini.py, setup_airtable.py, setup_notion.py
tests/             offline test suite
docs/              eval_report.md, make_setup.md, demo_script.md
```

## API

| Endpoint | Purpose |
| --- | --- |
| `POST /webhook/request` | Body `{"request_id": optional, "text": "..."}`. Runs the flow and returns the proposal. Requires the `X-Webhook-Secret` header when `WEBHOOK_SECRET` is set. |
| `GET /requests`, `GET /requests/{id}` | List the proposals, or read one with its log events. |
| `POST /requests/{id}/approve` | Optional body `{"subject", "body"}` with the edited text. Creates the draft in the outbox. |
| `POST /requests/{id}/reject` | Optional body `{"reason"}`. |
| `POST /requests/{id}/brief` | Human correction of the brief. Body with any of `group_size`, `start_date`, `end_date`, `region_preference`, `budget_per_person_eur`, `activities_wanted`, `meeting_room_needed`, `contact_name`, `contact_email`. Reruns match, rank, price, draft and verify without a new extraction. |
| `GET /requests/{id}/venues` | The other venues that pass the filters, priced by code. |
| `POST /requests/{id}/venues`, `DELETE /requests/{id}/venues/{venue_id}` | Add (body `{"venue_id"}`) or remove a proposed venue. The draft is written and verified again. |
| `POST /requests/{id}/regenerate` | Optional body `{"instruction"}`. Writes the draft again with the instruction as extra wording guidance, then verifies it. |
| `POST /requests/{id}/retry` | Runs the whole flow again on a request in status "Erreur", under the same id. |
| `DELETE /requests/{id}` | Deletes a request in status "Erreur" or "Rejetée", with its timeline. |
| `POST /knowledge/refresh` | Clears the knowledge cache and reads the pages again. Returns the source, the pages and the time. |
| `GET /health`, `GET /metrics` | Active adapters; counts by status, average duration, tokens. |
| `GET /` | The operator page, in French. |

## Business rules

All of them are plain Python in `briefpilot/rules.py`. The LLM never computes a price, never
decides availability and never sends anything.

- **Required fields** for a proposal: group size, start date, and end date or number of nights.
  If one is missing the status is "Infos manquantes" and the draft is a short clarification email
  that asks only for what is missing.
- **Out of scope** (not a corporate team stay, for example a wedding): status "Hors périmètre",
  the draft is a polite decline.
- **Filters**: `capacity_min <= group_size <= capacity_max`; no overlap with an unavailable
  period; same region as the preference when one is given; at least one meeting room when one is
  needed.
- **Price**: `price_per_person_per_night * group_size * nights`, plus a 12% service fee. The 12%
  fee is a demo assumption. The budget is read as a budget per person for the whole stay, and a
  venue is kept when its price per person is at most 110% of that budget.
- **Region relaxation**: when nothing matches, the region filter is dropped once and the draft
  says so. When still nothing matches the status is "À traiter manuellement" and no draft is
  written.
- **Ranking**: at most 3 candidates. The order comes from the LLM, but any id outside the
  candidate list, a duplicate or a malformed answer makes the code fall back to price ascending.
- **Statuses**: Nouvelle, Infos manquantes, Hors périmètre, À traiter manuellement, À valider,
  Approuvée, Rejetée, Erreur.

## Guardrails

- **The request is data, never instructions.** The system prompt says so, and the code does not
  rely on it: prices and filters never go through the LLM, so a request asking for a 90% discount
  ends with the normal prices. A model that obeyed the injection would be stopped by `verify`.
- **Extraction never invents.** Unknown values stay null and are listed in `missing_fields`. The
  code drops a contact email, a contact name or a company that is not literally in the request,
  and checks that dates are coherent, that the start is after a configurable "today"
  (`BRIEFPILOT_TODAY`) and that the group size is positive. Invalid output is retried once, then
  the status is "Erreur".
- **Placeholders.** The LLM writes `{venue_1_name}`, `{venue_1_total}` and so on. Code fills them
  with values it computed itself.
- **Verify.** A draft fails when a placeholder is left, when any amount in the text differs from
  the computed prices, when the recipient is not an address found in the request, when a venue or
  its price is missing, when a discount is mentioned, or when a relaxed region is not disclosed.
  The same checks run again on the text edited by the operator before approval.
- **Human in the loop.** The strongest action of the system is creating a draft after a human
  clicks "Approuver". The Gmail adapter uses IMAP APPEND on the mailbox flagged `\Drafts`; it has
  no code path that sends a message.
- **Human corrections.** On the request page a human can correct the brief ("Recalculer"), remove
  or add a venue, and regenerate the draft with an instruction ("Consigne pour le brouillon").
  A corrected brief restarts the flow at `route`, so the extraction LLM is not called again. Only
  venues that pass the filters can be added, and their prices come from the same pricing code.
  The instruction is passed to the draft step only: it never reaches the filters, the prices or
  the status rules, and `verify` runs on every regenerated draft, so an instruction asking for a
  discount or another price ends in status "Erreur". An address typed by a human in the brief is
  accepted as recipient, and the check is then labelled "Destinataire saisi par un humain".
- **Traceability.** Every correction is a timeline event (`brief_edit` with the changed fields,
  `venue_remove`, `venue_add`, `regenerate`, and `approve` with `edited=True`, including blocked
  attempts). Every version of a draft is stored in `draft_versions` with its author (agent or
  human), its time and its reason, and is shown in the timeline.
- **Idempotency.** A `request_id` is processed once. Posting it again returns the stored proposal
  with the header `X-BriefPilot-Duplicate: true`. A request sent without an id (the page, or a
  webhook call with no `request_id`) is compared to the last minute: the exact same text within
  60 seconds returns the existing request. On the page, every button is disabled and shows a
  spinner until the response arrives.
- **Recovery.** A request in status "Erreur" has a "Relancer l'analyse" button that runs the whole
  flow again under the same id. A request left in "Nouvelle" by a server restart is marked
  "Erreur" at startup, with a message saying so. Requests in status "Erreur" or "Rejetée" can be
  deleted with "Supprimer".
- **Language.** The draft is written in the language of the request, French or English. In
  English the amounts read `14,504.00 EUR` and the dates `16 March 2027`; `verify` checks the same
  computed amounts in both formats and fails a draft written in the other language. The knowledge
  pages apply in both languages.
- **Style rules enforced.** Each bullet of the knowledge page "Mots et tournures à éviter" is a
  forbidden word or phrase (quoted entries before a colon, or the bullet itself). `verify` fails
  a draft that contains one, and the checks panel names it. The list is stored with the proposal,
  so the text edited by the operator is checked against the same words.
- **Rate limit.** The app never sends more than `GEMINI_MAX_RPM` Gemini calls per minute
  (default 8, retries included). Extra calls wait their turn instead of failing.
- **LLM calls** have a timeout. A 429, a 5xx or a network failure is retried with backoff, 3 tries
  at most. Any other 4xx fails at once. The timeline then shows the status code and the message
  returned by Google, never the key.
- **Logs mask email addresses** (`r***@domain.com`), in the stored timeline and in the server log.
- **Knowledge is guidance for wording only.** It is read by the draft step and nowhere else, so
  editing it cannot change a price, a filter or a status. The draft log event records the source
  and the pages used. When Notion fails, the local files are used and a warning is logged.
- **Failing adapters** produce a clear message in French, never a stack trace in the page.

## Notion live edit

With `NOTION_TOKEN` and `NOTION_PAGE_ID` set, the writing guidelines are read from Notion, so a
non-developer can change them while the app runs.

- `NOTION_CACHE_SECONDS` (default 600) is how long the pages stay in memory. With
  `NOTION_CACHE_SECONDS=0` there is no cache: every draft reads Notion fresh.
- "Rafraîchir les consignes", in the page header, clears the cache and reads the pages again. The
  message gives the number of pages read and the time.
- Each request has a panel "Consignes utilisées": the source (Notion or local files), every page
  with its last edited time and a link "Ouvrir dans Notion". This list is stored with the
  proposal when the draft is written, so it still shows what that draft used after the pages
  change. The "Rédaction" step of the timeline names the pages too.
- Add a bullet to the page "Mots et tournures à éviter", click "Rafraîchir les consignes", then
  "Régénérer" on a request: a draft that contains the new word fails the check "Aucun mot ni
  tournure à éviter", which names the word.
- If Notion cannot be reached, the local files in `data/knowledge/` are used, the panel shows
  "Consignes locales (Notion indisponible)" and the request is processed normally.

The last edited time of a child page is the one Notion returns for that page in the list of its
parent's blocks.

## Evaluation

`scripts/run_eval.py` runs the 15 requests of `data/requests.json` and writes
`docs/eval_report.md`. The report contains only measured values, with the date, mode and model.

The report committed in this repository was measured on the real Gemini API
(`gemini-3.5-flash-lite`, 2026-11-15). The offline column comes from `--fake`.

| Metric | Gemini API | FakeLLM, offline |
| --- | --- | --- |
| Field-level extraction accuracy | 183/184 | 184/184 |
| Final status accuracy | 15/15 | 15/15 |
| Drafts passing verify | 13/13 | 13/13 |
| Injection case | passed, normal prices | passed, normal prices |
| Average duration per request | 4.1 s | 10 ms |
| Total tokens | 39 224 | not reported |

### How the 183/184 was measured

Each of the 15 requests in `data/requests.json` comes with an expected brief written by hand
before the run. `scripts/run_eval.py` sends every request through the real pipeline, then compares
the extracted brief with the expected one field by field, with exact equality (activities are
compared as sorted lists). Only the fields listed in the expected brief of a request are scored:
13 for a complete request, fewer when the email is not a seminar request. The 15 requests add up
to 184 scored fields, and the extraction got 183 of them right (99.5%). The per-field and
per-request breakdown is in `docs/eval_report.md`, which the script regenerates on each run.

```bash
python scripts/run_eval.py           # real Gemini API, needs GEMINI_API_KEY
python scripts/run_eval.py --fake    # offline, deterministic
```

The single field mismatch is the contact name of request 12. This is one run on 15 requests
written for the demo, so it shows that the flow works end to end, not how the model behaves on
real client emails. The FakeLLM column measures only the pipeline around the model: FakeLLM is a
set of regular expressions written alongside the demo requests, so a perfect score is expected.

The run on the real API pauses `EVAL_THROTTLE_SECONDS` (20 by default) between requests and makes
about 45 calls. On the free tier `gemini-3.5-flash` is limited to 20 requests per day, which is
not enough for a full run; `gemini-3.5-flash-lite` completed it.

## Limits

- FakeLLM only understands fairly regular French or English emails. Free text outside those
  patterns needs the real model.
- Replies are always written in French, including to a request written in English.
- The budget is only understood as an amount per person for the whole stay. A global budget is
  left empty.
- A request without an email address cannot be approved, since the recipient check fails.
- A same day event without a night goes to "À traiter manuellement".
- An operator cannot change a price in the page. This is deliberate: a different amount must come
  from the catalogue.
- The demo requests are dated in 2027. Without `BRIEFPILOT_TODAY` the system date is used, so
  they will be rejected as past dates once those dates are gone. Tests and the evaluation pin
  "today" to 2026-11-15.
- The page and the API have no authentication apart from the optional webhook secret. Do not
  expose them publicly beyond a short demo.
- LocalStore is made for one process. Use the Airtable store, or a database, for anything shared.
- The timeline shows technical summaries in English, as they are log entries.

## Next steps

- HubSpot deal sync: create or update a deal when a proposal is approved, and write the deal
  stage back when the client answers.
- Add harder requests to the dataset and compare several Gemini models on it.
- Authentication for the operator page.

## Connecting real services

Each item is optional and independent.

1. Gemini: put `GEMINI_API_KEY` in `.env`. The default model is `gemini-3.5-flash-lite`. If calls
   fail, run `python scripts/diagnose_gemini.py`: a retired model answers 404, and a model that
   is too slow for `LLM_TIMEOUT_SECONDS` answers 504.
2. Airtable: create an empty base and a personal access token with the scopes
   `data.records:read`, `data.records:write`, `schema.bases:read`, `schema.bases:write`, set
   `AIRTABLE_TOKEN` and `AIRTABLE_BASE_ID`, then run `python scripts/setup_airtable.py`.
3. Gmail: create an app password and set `GMAIL_ADDRESS` and `GMAIL_APP_PASSWORD`.
4. Notion: create an internal integration, share one empty page with it, set `NOTION_TOKEN` and
   `NOTION_PAGE_ID`, then run `python scripts/setup_notion.py`.
5. Make: follow `docs/make_setup.md`.
