# Project website

A static, single-page site: `index.html`, `css/style.css` and `js/main.js`, with no build step.
Open `index.html` in a browser to preview it.

## Finishing it

Search `index.html` for `TODO`. Red dashed boxes and red inline notes mark material that is not in the repo yet:

- **Photos:** put them in `assets/img/` and replace each `<div class="todo">…</div>` with
  `<img src="assets/img/NAME.jpg" alt="what the photo shows">`.
- **Demo video:** replace the box in Results (4b) with one of the two snippets in the comment above it
  (a YouTube embed, or an `.mp4` in `assets/video/`; keep files under ~50 MB for GitHub).
- **Results:** fill in the successful-sorts column (trials per tool) and paste the detector metrics from
  `python ros_workspaces/training/evaluate.py`.
- **Team:** add bios and photos (`assets/img/team/<name>.jpg`, then swap the initials in `.photo` for an `<img>`),
  and check the contributions, which were drafted from the git history.
- **Gripper:** confirm the model and link its data sheet.
- **Hero image:** swap the wrist-camera frame for a photo of the robot mid-grasp.

## Publishing with GitHub Pages

The workflow in `.github/workflows/pages.yml` publishes this folder with GitHub Actions.

1. One-time setup: in the repo on GitHub, go to Settings → Pages and set **Source** to **GitHub Actions**.
2. Merge to `main`. Every push to `main` that changes `docs/website/` redeploys the site. You can also run
   it by hand from the Actions tab ("Deploy website" → Run workflow).
3. The site is served at `https://lookoutitsabird.github.io/eecs106a-final-project/`.

All links in the page are relative, so it works at that URL and when opened locally.
