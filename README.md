# 24/7 Sarkari Naukri, College Admission & 12th Entrance Exam Bot

Ye automation **100% Free** hai aur **GitHub Actions** par chalta hai — matlab laptop band hone par bhi **24/7 har 30 minute mein** latest updates Telegram par bhejta rahega.

## Kaunsi Websites Use Ho Rahi Hain?
1. **Sarkari Naukri Forms:**
   - **FreeJobAlert** (`freejobalert.com/feed/`)
   - **SarkariExam** (`sarkariexam.com/feed/`)
   - **Google News (Sarkari Naukri)**
2. **College Admission & After 12th Entrance Exams (B.Tech, B.Sc, JEE, CUET, NEET, BITSAT, VITEEE):**
   - **Indian Express Education** (`indianexpress.com/section/education/feed/` — admission/entrance keywords ke saath)
   - **Google News (12th Entrance & Admission)**

## Telegram Message Template
Har post mein:
- **Image** (source article ki photo, agar available ho)
- **Category Tag** (Sarkari Naukri Form / Admission & Entrance Exam)
- **Headline** (Hinglish mein)
- **Summary** (Hinglish mein)
- **Exact Line from Source** (source article ki exact line)
- **Full Details & Form Link**

---

## Setup Kaise Karein (4 Easy Steps)

### Step 1: Telegram Bot aur Chat ID Banayein
1. Telegram par `@BotFather` ko `/newbot` bhejein aur apna **Bot Token** copy karein.
2. Channel mein bhejne ke liye bot ko channel ka **Admin** banayein aur `@channel_username` use karein (ya personal chat ke liye `@userinfobot` se apna numeric ID lein aur bot ko `/start` bhejein).

### Step 2: Free Hinglish AI Key Lein (Optional but Recommended)
Headline aur Summary ko natural **Hinglish** mein convert karne ke liye dono mein se koi ek **100% Free** API key lein:
- **Groq (Free):** [console.groq.com](https://console.groq.com) → API Keys → Create Key (`GROQ_API_KEY`)
- **Ya Google Gemini (Free):** [aistudio.google.com](https://aistudio.google.com) → Get API Key (`GEMINI_API_KEY`)

### Step 3: GitHub Par Upload Karein & Secrets Add Karein
1. [GitHub.com](https://github.com) par ek **Public** repository banayein (Public repo par GitHub Actions hamesha ke liye unlimited free hota hai).
2. Is folder ki saari files push/upload karein.
3. Repo ke **Settings → Secrets and variables → Actions → New repository secret** mein add karein:
   - `TELEGRAM_BOT_TOKEN` (Required)
   - `TELEGRAM_CHAT_ID` (Required)
   - `GROQ_API_KEY` ya `GEMINI_API_KEY` (Hinglish ke liye)

### Step 4: Test & Start!
Repo ke **Actions** tab → **24x7 News to Telegram** → **Run workflow** dabayein. Uske baad ye 24/7 apne aap chalta rahega!
