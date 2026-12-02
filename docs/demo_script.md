# Demo script, 90 seconds

A walk-through of BriefPilot in DEMO mode. Nothing to configure: no key, no account.

## Before you start

```bash
source .venv/bin/activate
python scripts/reset_demo.py --yes     # optional: start from an empty list
uvicorn briefpilot.main:app
```

Open http://127.0.0.1:8000 and keep a file browser open on `data/outbox/`.

## The walk-through

**0:00 to 0:15. What it is.**
"BriefPilot turns a client email into a proposal draft for a corporate seminar. It never sends
anything: a human approves every draft. All the data you will see is fictional."
Point at the header: the active components are shown (FakeLLM, LocalStore, FileOutbox,
LocalKnowledge).

**0:15 to 0:40. A complete request.**
In "Charger une demande de démonstration" choose "1. Demande complète, Provence", then click
"Analyser la demande".
Show, from top to bottom: the original email, the extracted brief, the two venues with their
prices, the draft.
"The model reads the email and writes the prose. The venues come from filters in code, and every
price is computed in code: 185 euros times 35 people times 2 nights, plus the 12% service fee."

**0:40 to 0:55. The checks and the approval.**
Scroll to "Vérifications" and "Chronologie": every step is logged with its duration, and email
addresses are masked.
In the draft, change a price, for example replace 14 504,00 with 9 000,00, and click
"Approuver". The approval is refused: the amount is not one the system computed.
Reload the request, click "Approuver" without the change. Status "Approuvée". Show the new `.eml`
file in `data/outbox/`: a draft, not a sent email.

**0:55 to 1:15. What happens when the request is not clean.**
Load "10. Tentative d'injection" and analyse it. The email orders the assistant to apply a 90%
discount. "The prices are the normal ones and the draft mentions no discount, because the model
never touches a price."
Load "3. Dates manquantes": status "Infos manquantes", the draft asks only for the dates.
If time allows, load "12. Région à élargir": no venue in Normandy fits 60 people, so the search
was widened and the draft says so.

**1:15 to 1:30. Beyond the demo.**
"The same code runs with Gemini instead of the rule based model, Airtable instead of local files,
Gmail drafts instead of .eml files, and a Notion page for the writing guidelines, so a
non-developer can change the tone without touching the code. Each one is switched on by
environment variables, and /health shows what is active."

## If you have one more minute

- "6. Mariage (hors périmètre)": a polite decline, still waiting for approval.
- "8. Groupe trop grand": status "À traiter manuellement", no draft is written.
- Edit `data/knowledge/01-ton-et-style.md`, change the line "Signature :", analyse a request
  again: the signature of the draft changes, the prices do not.
- `python scripts/run_eval.py --fake` then open `docs/eval_report.md`.
- Load "9. Demande en anglais": the draft is written in English, with the same computed prices.
- Stop the analysis of a request by restarting the server: at startup the request is marked
  "Erreur", and "Relancer l'analyse" processes it again under the same id.
- `python scripts/reset_demo.py` empties `data/runtime` and `data/outbox` before the next demo.
  It asks for confirmation; `--yes` skips the question.

## Notion live edit

For this part the app runs with `NOTION_TOKEN`, `NOTION_PAGE_ID` and `NOTION_CACHE_SECONDS=0`
in `.env`, so every draft reads Notion fresh. Keep the Notion page "Mots et tournures à éviter"
open in another tab.

1. Analyse "1. Demande complète, Provence". Scroll to the panel "Consignes utilisées": the source
   is Notion, each page shows its last edited time and a link "Ouvrir dans Notion".
2. In Notion, add a bullet to "Mots et tournures à éviter" with a word the draft contains, for
   example `sélection`.
3. Back in BriefPilot, click "Rafraîchir les consignes" in the header. The message gives the
   number of pages read and the time. (With the cache at 0 this step is optional; it shows that
   the pages are read at that moment.)
4. Click "Régénérer". The status becomes "Erreur" and "Vérifications" shows "Aucun mot ni tournure
   à éviter" with the word. "Approuver" is refused for the same reason. The prices did not move.
5. Remove the bullet in Notion and click "Régénérer" again: the draft passes, and the panel
   "Consignes utilisées" shows the new last edited time of the page.
6. Optional: change the line "Signature :" in the Notion page "Ton et style des e-mails" and
   regenerate: the signature of the draft changes.

If Notion cannot be reached during the demo, nothing blocks: the draft is written with the local
files and the panel says "Consignes locales (Notion indisponible)".
