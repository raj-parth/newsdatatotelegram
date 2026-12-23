"""24/7 Sarkari Naukri, College Admission & Entrance Exam News-to-Telegram Bot.

Fetches latest updates from configured RSS feeds, extracts an image and an
exact quote line from the source article, converts Headline + Summary to
Hinglish (when GROQ_API_KEY or GEMINI_API_KEY is configured), and posts
formatted updates to Telegram while avoiding duplicates via `sent_news.json`.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import feedparser
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
STATE_PATH = BASE_DIR / "sent_news.json"
IST = timezone(timedelta(hours=5, minutes=30))
REQUEST_TIMEOUT = 12
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}


def load_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    """Load JSON from disk, returning `default` if the file does not exist."""
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: dict[str, Any]) -> None:
    """Persist JSON data to disk with UTF-8 encoding."""
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def clean_text(raw_text: str) -> str:
    """Strip HTML tags and normalize whitespace."""
    text = re.sub(r"<[^>]+>", " ", raw_text or "")
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def first_sentence(text: str, max_len: int = 240) -> str:
    """Return the first clean sentence or bounded snippet from text."""
    text = clean_text(text)
    if not text:
        return ""
    match = re.search(r"^(.{40,}?[.!?])(?:\s|$)", text)
    snippet = match.group(1) if match else text
    if len(snippet) > max_len:
        snippet = snippet[: max_len - 3].rstrip() + "..."
    return snippet


def extract_rss_image(entry: Any) -> str:
    """Try extracting an image URL directly from RSS entry fields."""
    for key in ("media_content", "media_thumbnail"):
        media = entry.get(key)
        if isinstance(media, list) and media and media[0].get("url"):
            return str(media[0]["url"]).strip()

    for enc in entry.get("enclosures", []) or []:
        if str(enc.get("type", "")).startswith("image/") and enc.get("href"):
            return str(enc["href"]).strip()

    raw_html = entry.get("summary") or ""
    if "<img" in raw_html:
        soup = BeautifulSoup(raw_html, "html.parser")
        img = soup.find("img")
        if img and img.get("src"):
            return str(img["src"]).strip()
    return ""


def scrape_article_details(url: str, fallback_summary: str) -> tuple[str, str]:
    """Fetch source page to extract (image_url, exact_line_from_source)."""
    image_url = ""
    exact_line = ""

    # Google News RSS links are JS/meta redirects; skip heavy scraping on them
    if "news.google.com" in url:
        return image_url, first_sentence(fallback_summary)

    try:
        resp = requests.get(url, timeout=REQUEST_TIMEOUT, headers=HEADERS)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        for meta_attr in (
            {"property": "og:image"},
            {"name": "twitter:image"},
            {"property": "twitter:image"},
        ):
            tag = soup.find("meta", attrs=meta_attr)
            if tag and tag.get("content"):
                image_url = str(tag["content"]).strip()
                break

        boilerplate_words = ("cookie", "subscribe", "copyright", "privacy policy", "sign in")
        for p in soup.find_all("p"):
            txt = clean_text(p.get_text(" ", strip=True))
            if len(txt) < 60:
                continue
            if any(bad in txt.lower() for bad in boilerplate_words):
                continue
            exact_line = first_sentence(txt, max_len=240)
            break
    except Exception:
        pass

    if not exact_line:
        exact_line = first_sentence(fallback_summary)

    return image_url, exact_line


def generate_hinglish(title: str, summary: str, category: str) -> tuple[str, str]:
    """Convert Headline & Summary into natural Hinglish via Groq or Gemini free API."""
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    prompt = (
        "Convert the following Indian student/job news into natural Hinglish "
        "(Hindi written in English/Roman script, simple and clear for Indian students).\n"
        f"Category: {category}\n"
        f"Title: {title}\n"
        f"Details: {summary or title}\n\n"
        "Return ONLY valid JSON with two keys:\n"
        '{"headline": "short catchy Hinglish headline (max 15 words)", '
        '"summary": "2 crisp Hinglish sentences covering key details like exam/post, eligibility or dates if mentioned (max 45 words)"}'
    )

    if groq_key:
        try:
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {groq_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "llama-3.1-8b-instant",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.4,
                    "response_format": {"type": "json_object"},
                },
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            data = json.loads(resp.json()["choices"][0]["message"]["content"])
            return str(data["headline"]).strip(), str(data["summary"]).strip()
        except Exception as exc:
            print(f"[WARN] Groq Hinglish fallback: {exc}", file=sys.stderr)

    if gemini_key:
        try:
            resp = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={gemini_key}",
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"responseMimeType": "application/json"},
                },
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            raw = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            data = json.loads(raw)
            return str(data["headline"]).strip(), str(data["summary"]).strip()
        except Exception as exc:
            print(f"[WARN] Gemini Hinglish fallback: {exc}", file=sys.stderr)

    # Fallback if no AI key is configured
    clean_sum = first_sentence(summary, max_len=200) or title
    return title, clean_sum


def fetch_feed_items(feed_cfg: dict[str, Any]) -> list[dict[str, str]]:
    """Fetch and filter entries from a single configured RSS feed."""
    feed_name = feed_cfg.get("name", "News")
    category = feed_cfg.get("category", "Update")
    feed_url = feed_cfg.get("url", "")
    keywords = [kw.lower() for kw in feed_cfg.get("keywords", [])]

    resp = requests.get(feed_url, timeout=REQUEST_TIMEOUT, headers=HEADERS)
    resp.raise_for_status()
    parsed = feedparser.parse(resp.content)

    items: list[dict[str, str]] = []
    for entry in parsed.entries:
        link = (entry.get("link") or "").strip()
        title = clean_text(entry.get("title") or "")
        if not link or not title:
            continue

        raw_summary = clean_text(entry.get("summary") or entry.get("description") or "")
        if keywords:
            haystack = f"{title} {raw_summary}".lower()
            if not any(kw in haystack for kw in keywords):
                continue

        items.append(
            {
                "id": (entry.get("id") or link).strip(),
                "category": category,
                "source": feed_name,
                "title": title,
                "raw_summary": raw_summary,
                "rss_image": extract_rss_image(entry),
                "link": link,
            }
        )
    return items


def format_whatsapp_text(item: dict[str, str]) -> str:
    """Format a Hinglish news item using WhatsApp markdown."""
    return (
        f"📢 *{item['category']}*\n\n"
        f"🔥 *{item['hinglish_headline']}*\n\n"
        f"📝 *Summary:*\n{item['hinglish_summary']}\n\n"
        f"💬 *Exact Line from Source:*\n\"{item['exact_line'] or item['title']}\"\n\n"
        f"🔗 {item['link']} | 📰 {item['source']}"
    )


def send_to_whatsapp(
    token: str,
    phone_number_id: str,
    to_number: str,
    item: dict[str, str],
    template_name: str = "",
    template_lang: str = "en",
) -> None:
    """Send update via official Meta WhatsApp Cloud API (template or media/text)."""
    url = f"https://graph.facebook.com/v21.0/{phone_number_id}/messages"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    if template_name:
        payload: dict[str, Any] = {
            "messaging_product": "whatsapp",
            "to": to_number,
            "type": "template",
            "template": {
                "name": template_name,
                "language": {"code": template_lang},
                "components": [
                    {
                        "type": "body",
                        "parameters": [
                            {"type": "text", "text": item["hinglish_headline"][:250]},
                            {"type": "text", "text": item["hinglish_summary"][:500]},
                            {"type": "text", "text": (item["exact_line"] or item["title"])[:300]},
                            {"type": "text", "text": item["link"][:500]},
                        ],
                    }
                ],
            },
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        return

    text_body = format_whatsapp_text(item)
    image_url = item.get("image_url", "")
    if image_url:
        img_payload = {
            "messaging_product": "whatsapp",
            "to": to_number,
            "type": "image",
            "image": {"link": image_url, "caption": text_body[:1024]},
        }
        resp = requests.post(url, headers=headers, json=img_payload, timeout=REQUEST_TIMEOUT)
        if resp.ok:
            return

    txt_payload = {
        "messaging_product": "whatsapp",
        "to": to_number,
        "type": "text",
        "text": {"preview_url": True, "body": text_body[:4096]},
    }
    resp = requests.post(url, headers=headers, json=txt_payload, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()


def format_telegram_message(item: dict[str, str], max_chars: int = 1000) -> str:
    """Format the Hinglish news item into the Telegram HTML template."""
    category = html.escape(item["category"])
    headline = html.escape(item["hinglish_headline"])
    summary = html.escape(item["hinglish_summary"])
    exact_line = html.escape(item["exact_line"] or item["title"])
    source = html.escape(item["source"])
    link = html.escape(item["link"], quote=True)

    msg = (
        f"📢 <b>{category}</b>\n\n"
        f"🔥 <b>{headline}</b>\n\n"
        f"📝 <b>Summary:</b>\n{summary}\n\n"
        f'💬 <b>Exact Line from Source:</b>\n"{exact_line}"\n\n'
        f'🔗 <a href="{link}">Full Details & Form Link</a> | 📰 {source}'
    )

    if len(msg) > max_chars:
        # Trim exact_line if photo caption approaches Telegram's 1024-char limit
        overflow = len(msg) - max_chars + 3
        trimmed = html.escape((item["exact_line"] or item["title"])[: max(40, len(exact_line) - overflow)] + "...")
        msg = (
            f"📢 <b>{category}</b>\n\n"
            f"🔥 <b>{headline}</b>\n\n"
            f"📝 <b>Summary:</b>\n{summary}\n\n"
            f'💬 <b>Exact Line from Source:</b>\n"{trimmed}"\n\n'
            f'🔗 <a href="{link}">Full Details & Form Link</a> | 📰 {source}'
        )
    return msg


def send_to_telegram(token: str, chat_id: str, caption: str, image_url: str) -> None:
    """Send photo+caption to Telegram, falling back to text message if needed."""
    if image_url:
        photo_url = f"https://api.telegram.org/bot{token}/sendPhoto"
        resp = requests.post(
            photo_url,
            json={
                "chat_id": chat_id,
                "photo": image_url,
                "caption": caption,
                "parse_mode": "HTML",
            },
            timeout=REQUEST_TIMEOUT,
        )
        if resp.ok:
            return
        print(f"[WARN] sendPhoto failed ({resp.status_code}), falling back to text.", file=sys.stderr)

    msg_url = f"https://api.telegram.org/bot{token}/sendMessage"
    for attempt in range(2):
        resp = requests.post(
            msg_url,
            json={
                "chat_id": chat_id,
                "text": caption,
                "parse_mode": "HTML",
                "disable_web_page_preview": False,
            },
            timeout=REQUEST_TIMEOUT,
        )
        if resp.status_code == 429 and attempt == 0:
            retry_after = resp.json().get("parameters", {}).get("retry_after", 5)
            time.sleep(float(retry_after) + 1)
            continue
        resp.raise_for_status()
        return


def is_urgent_item(item: dict[str, str], urgent_keywords: list[str]) -> bool:
    """Return True if the article matches any high-priority exam/form keyword."""
    if not urgent_keywords:
        return False
    haystack = f"{item.get('title', '')} {item.get('raw_summary', '')}".lower()
    return any(re.search(rf"\b{re.escape(kw.lower())}\b", haystack) for kw in urgent_keywords)


def collect_new_items(
    feeds: list[dict[str, Any]],
    sent_set: set[str],
    limit: int,
    urgent_only: bool = False,
    urgent_keywords: list[str] | None = None,
) -> list[dict[str, str]]:
    """Collect up to `limit` unseen items across all configured feeds."""
    new_items: list[dict[str, str]] = []
    seen_in_run: set[str] = set()
    urgent_kws = urgent_keywords or []

    for feed_cfg in feeds:
        if not feed_cfg.get("url"):
            continue
        try:
            entries = fetch_feed_items(feed_cfg)
        except Exception as exc:
            print(f"[WARN] Failed '{feed_cfg.get('name')}': {exc}", file=sys.stderr)
            continue

        for item in entries:
            item_id = item["id"]
            if item_id in sent_set or item_id in seen_in_run:
                continue
            if is_urgent_item(item, urgent_kws):
                item["category"] = f"🚨 IMPORTANT: {item['category']}"
            elif urgent_only:
                continue
            seen_in_run.add(item_id)
            new_items.append(item)
            if len(new_items) >= limit:
                return new_items

    return new_items


def main() -> int:
    parser = argparse.ArgumentParser(description="24/7 Sarkari & Entrance Exam Telegram Bot")
    parser.add_argument(
        "--mode",
        choices=["auto", "daily", "urgent"],
        default="auto",
        help="auto: daily digest at 7 AM IST, urgent-only at other times.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch, enrich, and print messages without sending to Telegram or saving state.",
    )
    args = parser.parse_args()

    load_dotenv(BASE_DIR / ".env")
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    wa_token = os.getenv("WHATSAPP_TOKEN", "").strip()
    wa_phone_id = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "").strip()
    wa_to = os.getenv("WHATSAPP_TO", "").strip()
    wa_template = os.getenv("WHATSAPP_TEMPLATE_NAME", "").strip()
    wa_lang = os.getenv("WHATSAPP_TEMPLATE_LANG", "en").strip() or "en"

    has_telegram = bool(token and chat_id)
    has_whatsapp = bool(wa_token and wa_phone_id and wa_to)

    if not args.dry_run and not has_telegram and not has_whatsapp:
        print(
            "[ERROR] Configure Telegram (TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID) "
            "or WhatsApp (WHATSAPP_TOKEN + WHATSAPP_PHONE_NUMBER_ID + WHATSAPP_TO).",
            file=sys.stderr,
        )
        return 1

    config = load_json(CONFIG_PATH, {"max_posts_per_run": 8, "max_history": 500, "feeds": []})
    state = load_json(STATE_PATH, {"sent_ids": [], "last_daily_date": ""})

    now_ist = datetime.now(IST)
    today_ist = now_ist.strftime("%Y-%m-%d")
    daily_hour = int(config.get("daily_hour_ist", 7))

    effective_mode = args.mode
    if effective_mode == "auto":
        if now_ist.hour == daily_hour and state.get("last_daily_date") != today_ist:
            effective_mode = "daily"
        else:
            effective_mode = "urgent"

    urgent_only = effective_mode == "urgent"
    limit = int(config.get("max_urgent_per_run", 3) if urgent_only else config.get("max_posts_per_run", 8))
    urgent_keywords = config.get("urgent_keywords", [])

    sent_ids: list[str] = state.get("sent_ids", [])
    sent_set = set(sent_ids)
    max_history = int(config.get("max_history", 500))

    print(f"Running in '{effective_mode}' mode (IST: {now_ist.strftime('%Y-%m-%d %H:%M')}).")
    raw_items = collect_new_items(
        config.get("feeds", []),
        sent_set,
        limit,
        urgent_only=urgent_only,
        urgent_keywords=urgent_keywords,
    )
    if not raw_items:
        print("No matching new updates found.")
        if not args.dry_run and effective_mode == "daily":
            state["last_daily_date"] = today_ist
            save_json(STATE_PATH, state)
        return 0

    print(f"Found {len(raw_items)} new update(s).")
    for item in raw_items:
        page_img, exact_line = scrape_article_details(item["link"], item["raw_summary"])
        image_url = item["rss_image"] or page_img
        hinglish_headline, hinglish_summary = generate_hinglish(
            item["title"], item["raw_summary"] or exact_line, item["category"]
        )

        item["exact_line"] = exact_line
        item["hinglish_headline"] = hinglish_headline
        item["hinglish_summary"] = hinglish_summary
        caption = format_telegram_message(item)

        if args.dry_run:
            print("=" * 50)
            print(f"IMAGE: {image_url or '(none)'}")
            print(caption)
            continue

        if has_telegram:
            send_to_telegram(token, chat_id, caption, image_url)
        if has_whatsapp:
            item["image_url"] = image_url
            send_to_whatsapp(wa_token, wa_phone_id, wa_to, item, wa_template, wa_lang)
        sent_ids.append(item["id"])
        print(f"Sent: {hinglish_headline}")
        time.sleep(1.5)

    if not args.dry_run:
        state["sent_ids"] = sent_ids[-max_history:]
        if effective_mode == "daily":
            state["last_daily_date"] = today_ist
        save_json(STATE_PATH, state)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
