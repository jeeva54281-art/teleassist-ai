# Deploy TeleAssist AI to a public URL (Streamlit Community Cloud, free)

You need a free GitHub account, a free Streamlit account (sign in with GitHub) and your free Groq key.
Nothing here costs money.

## 1. Put the code on GitHub (in the browser, no installs)

1. Sign in at https://github.com and click **New** (or go to https://github.com/new).
2. Repository name: `teleassist-ai`. Choose **Public** (simplest) or Private. Do not tick "Add a README". Click **Create repository**.
3. On the new empty repository page, click **uploading an existing file**.
4. Open the folder `TeleAssist upload to GitHub` on your Desktop, select **everything inside it** (Cmd+A) and drag it onto the GitHub page. Do not drag the folder itself: `app.py` must be at the top level.
   - The `.streamlit` folder and `.env.example` are hidden on a Mac. Press **Cmd+Shift+.** in Finder to show them before you select all. (If you miss them the app still works; `.streamlit` only holds the colour theme.)
5. Wait until every file is listed, then click **Commit changes**.

The folder contains no keys. Your key goes into Streamlit's Secrets in step 2, never into GitHub.

## 2. Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io and **Continue with GitHub**. Allow access when asked.
2. Click **Create app**, then **Deploy a public app from GitHub**.
3. Repository: `<your-username>/teleassist-ai`, branch `main`, main file path `app.py`. App URL: pick a name such as `teleassist-ai`.
4. Click **Advanced settings**:
   - **Python version:** 3.12
   - **Secrets:** paste these lines, with your real Groq key:
     ```toml
     GROQ_API_KEY = "gsk_your_key_here"
     ALLOW_KEY_FORM = "false"
     ```
5. Click **Save**, then **Deploy**. The first build takes about 3 to 5 minutes. Your link looks like `https://teleassist-ai.streamlit.app`.

## If something goes wrong

- **"Unable to deploy" from the Deploy button inside the local app:** that button only works for code that is already on GitHub. Use share.streamlit.io as above instead.
- **Answers say "could not sign in to the answer service":** the key in Secrets is wrong. Fix it under **App settings > Secrets**; the app restarts by itself.
- **Build fails on chromadb / sqlite3:** make sure `requirements.txt` was uploaded unchanged and Python is 3.12.
- **The app sleeps after a few days without visitors:** open the link and click **Yes, get this app back up**.
