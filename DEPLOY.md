# Putting the assistant online

The app runs on your own computer by default (see [USAGE.md](USAGE.md)). This guide puts a copy on the internet so other people can try it, and also publishes the case-study page. Both are optional and free.

**Live demo:** https://contextual-recall.onrender.com (access code: `assistant`)

GitHub can only host static pages, so there are two separate parts:

| Part | Where it lives | What it is |
|---|---|---|
| Case-study page | GitHub Pages | Plain HTML, no server needed |
| The assistant itself | Render (free web service) | A Python server that has to keep running |

## 1. Before you start (on your Mac)

```bash
cd ~/Projects/Personalized-AI-Assistant-with-Contextual-Recall
git pull
source .venv/bin/activate
pytest -q
```

All tests should pass. Never put your API key in a file that is committed; it goes into Render's settings only.

## 2. Publish the assistant on Render

1. Sign in at [render.com](https://render.com) with your GitHub account.
2. Choose **New → Blueprint** and select this repository. Render reads `render.yaml`.
3. Fill in the two values that are kept out of GitHub:
   - `GOOGLE_API_KEY`: a Gemini key from [aistudio.google.com](https://aistudio.google.com). Use a key you have never shown in a screenshot.
   - `ACCESS_CODE`: any phrase you choose. Visitors must enter it once.
4. Click **Apply** and wait a few minutes for the build.
5. Open the link Render shows (it ends in `onrender.com`). The page asks for the access code, then works as it does locally.

What makes this setup fit the free plan:

- `Dockerfile` builds a slim image from `requirements-deploy.txt`, with no PyTorch.
- Chat and embeddings both use Gemini (`LLM_PROVIDER=gemini`, `EMBEDDING_PROVIDER=gemini`), so memory stays small.
- `render.yaml` points Render's health check at `/health`.

## 3. The access code

When `ACCESS_CODE` is set, every route that reads or changes data needs the header `X-Access-Code`. The page, `/health` and static files stay open. The web page asks for the code once and remembers it in the browser. To change it, edit the value in Render (Environment tab) and save. Leave it empty when running on your Mac.

Without it, anyone with the link could use up your free Gemini quota (500 requests a day), so do not remove it on a public link.

### The code is public in this repo

The repo is public, so anyone who reads the README can use the demo with your Gemini key. If the link spreads, strangers could use up the 500 free requests a day, and the demo would stop working for the people you want to see it, such as recruiters. You can close that gap at any time by changing the code:

1. In Render, open **Environment**, edit `ACCESS_CODE`, then save. Render restarts the service with the new code.
2. Remove the code from `README.md` and this file, then share it in your CV or application messages instead.

## 4. Things to expect on the free plan

- **Sleeping:** after about 15 minutes without visitors the service sleeps. The next visit takes up to a minute to wake it.
- **Forgetting:** chats and memories are saved on the server's disk, which is wiped on every restart or redeploy. A paid plan with a disk keeps them.
- **Separate memory:** the online copy starts empty. Memories made on your Mac used a different embedding model, so they cannot be moved across.
- **Rate limits:** Gemini's free limits apply to the key you gave Render.

## 5. Updating the online copy

Render rebuilds automatically each time you push to `main`:

```bash
git add -A
git commit -m "Describe the change"
git push
```

## 6. Publish the case study (GitHub Pages)

1. Open the repository on GitHub and go to **Settings → Pages**.
2. Under **Build and deployment**, set **Source** to **Deploy from a branch**.
3. Choose branch `main` and folder `/ (root)`, then click **Save**.
4. After a minute the page is live at `https://manjuv03.github.io/Personalized-AI-Assistant-with-Contextual-Recall/case-study/`, which is the link in the README.

## 7. Fixing common problems

| What you see | What to do |
|---|---|
| Build fails on Render | Open the **Logs** tab. Most failures are a missing package; check `requirements-deploy.txt`. |
| Page keeps asking for the code | The code is wrong. Check `ACCESS_CODE` in Render, then clear the saved one by running `localStorage.removeItem("cr-access")` in the browser console, or use a private window. |
| "The model is busy right now" | Gemini is rate-limiting. Wait a minute and try again. |
| First reply is slow | The service was asleep. It is quick after the first request. |
| Replies say the key is invalid | Re-enter `GOOGLE_API_KEY` in Render and redeploy. |
| Case-study link shows a 404 | GitHub Pages is not switched on yet (step 6), or it is still building. |
