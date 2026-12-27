# Scientific Figure Extractor

Upload a research PDF and extract figure images with their associated captions.

## Stack

- FastAPI backend
- Single-page HTML frontend served by FastAPI
- PyMuPDF for PDF parsing and cropping

## Local run

```powershell
python -m pip install -r requirements.txt
python -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```

Then open `http://127.0.0.1:8000`.

## Render deploy

This repo includes `render.yaml`, so Render can deploy it as a Python web service.

Start command:

```powershell
uvicorn api:app --host 0.0.0.0 --port $PORT
```

## Payment setup (Ghana)

The app uses Paystack's secure hosted checkout. Customers enter card details there, and Google Pay can also appear for eligible customers. To turn it on:

1. Create and verify a Paystack business account for Ghana.
2. In Paystack, create a monthly subscription plan and enable **Card** and **Google Pay** under payment channels.
3. Copy the plan code from Paystack.
4. In Render, open this service's **Environment** settings. Set `PAYSTACK_SECRET_KEY` to the secret API key from Paystack, and `PAYSTACK_PLAN_CODE` to the plan code. Keep the secret key private; never put it in the website or send it in chat.
5. Deploy the updated service. The `PUBLIC_BASE_URL` setting is already in `render.yaml`.

Render's environment settings are required because they hold the private Paystack key. The repository cannot set that secret on your behalf.

### Access for paid customers

After a successful Paystack payment, the callback verifies the transaction and automatically creates a paid API key in `paid_accounts.json`. The browser stores that key locally and uses it for future uploads. Configure `PAID_MONTHLY_PAGE_LIMIT` to choose the included monthly pages.

### Other environment settings

Optional settings in Render:

- `ANON_MONTHLY_PAGE_LIMIT`: pages allowed per anonymous IP per month. Default: `25`.
- `API_KEYS`: comma-separated paid keys and monthly page limits, for example `customer_key_1=500,customer_key_2=2000`.
- `MASTER_API_KEY`: optional unlimited admin key.
- `PAYSTACK_SECRET_KEY`: Paystack secret key (required for checkout).
- `PAYSTACK_PLAN_CODE`: Paystack plan code (required for checkout).
- `PAID_MONTHLY_PAGE_LIMIT`: pages included for automatically issued paid keys. Default: `500`.
- `PUBLIC_BASE_URL`: public Render URL, already set in `render.yaml`.
- `USAGE_STORE_PATH`: optional path for usage JSON. Default: `usage_store.json` beside the app.
- `PAID_ACCOUNTS_PATH`: optional path for paid account records. Default: `paid_accounts.json` beside the app.

Paid users pass their key as the `X-API-Key` header. The browser app stores the key locally and sends it with extraction requests.
