"""Batch-look-up PPD UPCs in the Kroger Products API for one store.
  python src/fetch_prices.py --test            # 200 UPCs, prints hit rate + batch-size check
  python src/fetch_prices.py                   # full run, resumable (Ctrl-C safe)
Output: kroger/prices_<LOC>.jsonl (one Kroger product per line) + kroger/progress_<LOC>.txt
"""
import argparse, base64, json, os, sys, time, re, functools
print = functools.partial(print, flush=True)
import pandas as pd, requests

CLIENT_ID = os.environ["KROGER_CLIENT_ID"]
CLIENT_SECRET = os.environ["KROGER_CLIENT_SECRET"]
BASE = "https://api.kroger.com/v1"
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # always run from workspace root
os.makedirs("kroger", exist_ok=True)
LOC = "66000124"          # Fry's Rural & Southern, Tempe
BATCH = 50
SLEEP = 0.6               # ~1.6 req/s; Akamai tarpits faster clients

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) nutrition-price-research/1.0",
                        "Accept": "application/json"})

def get_with_retry(url, **kw):
    """Hard deadline per attempt; exponential backoff on hangs/5xx. Returns Response or None after 5 tries."""
    for attempt in range(5):
        try:
            r = SESSION.get(url, timeout=(10, 20), **kw)
            if r.status_code < 500 and r.status_code != 429: return r
            wait = 60 if r.status_code == 429 else 5 * 2**attempt
            print(f"  HTTP {r.status_code}, retry in {wait}s"); time.sleep(wait)
        except requests.RequestException as e:
            wait = 5 * 2**attempt
            print(f"  {type(e).__name__}: retry in {wait}s"); time.sleep(wait)
    return None

def token():
    auth = base64.b64encode(f"{CLIENT_ID}:{CLIENT_SECRET}".encode()).decode()
    r = SESSION.post(f"{BASE}/connect/oauth2/token", headers={"Authorization": f"Basic {auth}"},
                      data={"grant_type": "client_credentials", "scope": "product.compact"}, timeout=30)
    r.raise_for_status(); return r.json()["access_token"], time.time() + r.json().get("expires_in", 1800) - 60

def to_kroger_id(upc12):
    """PPD stores UPC-A (12 digits incl. check digit). Kroger productId = UPC without check digit, zfill(13)."""
    d = re.sub(r"\D", "", str(upc12))
    if len(d) == 12: d = d[:-1]
    return d.zfill(13)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--test", action="store_true"); ap.add_argument("--loc", default=LOC)
    a = ap.parse_args(); loc = a.loc
    items = pd.read_csv("ppd_items.csv", dtype={"upc": str}, usecols=["upc"])
    ids = sorted({to_kroger_id(u) for u in items.upc.dropna() if len(re.sub(r"\D", "", str(u))) == 12})
    out_path, prog_path = f"kroger/prices_{loc}.jsonl", f"kroger/progress_{loc}.txt"
    start = int(open(prog_path).read() or 0) if (os.path.exists(prog_path) and not a.test) else 0
    if a.test: ids = ids[::len(ids)//200][:200]      # 200 spread across the UPC space
    print(f"{len(ids)} ids | starting at batch offset {start} | {len(ids)//BATCH+1} batches")

    tok, exp = token(); H = {"Authorization": f"Bearer {tok}"}
    hits = calls = 0; t0 = time.time()
    out = open(out_path if not a.test else "kroger/test_sample.jsonl", "a" if not a.test else "w", encoding="utf-8")
    try:
        for i in range(start, len(ids), BATCH):
            if time.time() > exp: tok, exp = token(); H = {"Authorization": f"Bearer {tok}"}
            chunk = ids[i:i+BATCH]
            r = get_with_retry(f"{BASE}/products", headers=H,
                               params={"filter.productId": ",".join(chunk), "filter.locationId": loc})
            calls += 1
            if r is None:
                print("gave up on batch after 5 tries — progress saved, rerun to resume"); break
            if r.status_code == 401:
                tok, exp = token(); H = {"Authorization": f"Bearer {tok}"}; continue
            if r.status_code != 200:
                print("ERROR", r.status_code, r.text[:300]); break
            data = r.json().get("data", [])
            for p in data: out.write(json.dumps(p) + "\n")
            out.flush()
            hits += len(data)
            if not a.test: open(prog_path, "w").write(str(i + BATCH))
            if calls % 20 == 0 or a.test:
                print(f"batch {i//BATCH}: {len(data)} hits | total {hits}/{min(i+BATCH,len(ids))} ({hits/min(i+BATCH,len(ids)):.1%}) | {calls} calls | {time.time()-t0:.0f}s")
            time.sleep(SLEEP)
    except KeyboardInterrupt:
        print("interrupted — progress saved, rerun to resume")
    out.close()
    print(f"\nDONE: {hits} products found from {min(i+BATCH,len(ids))} ids in {calls} calls")
    if a.test:
        print("If the first batch returned >0 but the API rejected 50 ids, lower BATCH. "
              f"Projected full run: {len(pd.read_csv('ppd_items.csv', usecols=['upc']))//BATCH} calls.")

if __name__ == "__main__": main()
