# Make scenario: new Airtable record to BriefPilot

This guide builds a Make scenario that watches an Airtable table for new client requests and
posts each one to `POST /webhook/request`. BriefPilot then writes the proposal draft, which waits
for a human in the operator page.

The names of buttons in Make and Airtable change from time to time. If a label differs, look for
the closest equivalent.

## What you need

- BriefPilot running locally (`uvicorn briefpilot.main:app`).
- An Airtable base with a table that receives the raw requests. The simplest setup is a dedicated
  table named `Inbox` with two fields:
  - `Text` (long text): the email of the client.
  - `Created` (created time): Make uses it to find new records.
- A Make account.

Use a table other than `Requests`. BriefPilot writes its own results to `Requests` when the
Airtable store is active, and a scenario watching that table would feed BriefPilot its own
output.

## 1. Protect the webhook

Add a shared secret to `.env`, then restart the server:

```
WEBHOOK_SECRET=choose-a-long-random-value
```

From now on `POST /webhook/request` answers 401 unless the header `X-Webhook-Secret` carries this
value.

## 2. Expose the local server with a tunnel

Make runs in the cloud and cannot reach `127.0.0.1`. Open a tunnel to port 8000 with the tool of
your choice. Two common options:

```bash
cloudflared tunnel --url http://127.0.0.1:8000
```

```bash
ngrok http 8000
```

Both print a public HTTPS address, for example `https://example-name.trycloudflare.com`. Check it:

```bash
curl https://YOUR-TUNNEL-ADDRESS/health
```

The tunnel exposes the whole application, including the operator page, which has no login. Keep
it open only for the time of the demo and close it afterwards. The address usually changes each
time the tunnel restarts, so update the scenario when it does.

## 3. Create the scenario

1. In Make, create a new scenario.
2. Add the first module: **Airtable, Watch Records**.
   - Connection: create one with an Airtable personal access token that can read the base.
   - Base and table: your base, table `Inbox`.
   - Trigger field: `Created`.
   - Label field: `Text`.
   - Limit: 5 records per run is plenty for a demo.
   - When Make asks where to start, choose "From now on".
3. Add a second module: **HTTP, Make a request**.
   - URL: `https://YOUR-TUNNEL-ADDRESS/webhook/request`
   - Method: `POST`
   - Headers:
     - `X-Webhook-Secret`: the value from step 1
   - Body type: `Raw`, content type `JSON (application/json)`
   - Request content:

     ```json
     {
       "request_id": "{{1.id}}",
       "text": {{toJSON(1.Text)}}
     }
     ```

     Pick `id` and `Text` from the mapping panel of the Airtable module rather than typing them.
     `toJSON` (or the equivalent text escaping function offered by Make) keeps line breaks and
     quotes in the email from breaking the JSON. If you prefer, choose the body type that lets
     you fill a JSON structure field by field, with the fields `request_id` and `text`.
   - Parse response: yes.
   - Timeout: 120 seconds. A request takes a few seconds with the real model.
4. Optional third module: **Airtable, Update a Record** on `Inbox`, to write back
   `status` from the response into a field of your choice.

Using the Airtable record id as `request_id` makes the scenario safe to replay: BriefPilot
processes a given id once and returns the stored proposal afterwards, with the response header
`X-BriefPilot-Duplicate: true`.

## 4. Test

1. Click "Run once" in Make.
2. Add a record to `Inbox` and paste one of the texts from `data/requests.json` into `Text`.
3. The HTTP module should show status 200 and a JSON body with `status` (for example
   "À valider"), `candidates` and `email_body`.
4. Open the operator page: the request is in the list, ready to be approved or rejected.

Then switch the scenario on and choose a schedule, for example every 15 minutes.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| 401 "Secret du webhook manquant ou invalide." | The `X-Webhook-Secret` header is missing or differs from `WEBHOOK_SECRET`. |
| 422 "Requête invalide" | The body is not valid JSON or `text` is empty. Check the escaping of the email text. |
| 400 "Identifiant de demande invalide" | `request_id` may only contain letters, digits, dashes, dots and underscores, 64 characters at most. |
| 502 "Stockage indisponible" | The store adapter failed. The message says why, for example a wrong Airtable token. |
| Connection error or timeout | The tunnel is closed or its address changed. Restart it and update the URL. |
| Status "Erreur" in the response | The request was received but the flow failed. Open it in the page: the timeline shows the failing step. |
