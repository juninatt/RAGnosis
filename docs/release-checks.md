# Release checks

What is checked before a release, and a log of the checks that cannot be
automated. CI covers the code and the page in a real browser, and the scorecard
covers the answers; the manual checks cover what is left: installing from
scratch, and real answers on the page.

## Checklist

Before tagging a release:

**Automated**

- [ ] CI is green on Linux and Windows for the commit to be tagged. Its browser
      tests (`tests/browser/`) check, with a fake model, that the answer, the
      time line and links to Wikipedia show, that the length choice is
      remembered after a reload, what errors look like, dark mode and phone
      width.
- [ ] `uv run python -m ragnosis evaluate` reaches the required level (85 %)
      with the default settings; add the scorecard to
      [evaluation.md](evaluation.md) if prompts, models or search changed.

**Manual** (log the result below)

- [ ] **Clean install:** clone into an empty, short folder and follow
      *Getting started* in the README word for word, through a first answer
      with `ask` and in the web UI.
- [ ] **Web UI:** with the real model, ask one question in Swedish with a short
      answer and one in English with a detailed one; check that each answer
      streams in, is correct and cites sources that support it.
- [ ] **Only if the page's look changed:** look at it in light and dark mode and
      at phone width, as the browser tests do not notice what is ugly or
      misplaced, and take a new screenshot for the README
      (`docs/images/web-ui.png`).
- [ ] `CHANGELOG.md` has a section for the version, and `pyproject.toml`
      carries the version.

## Log

Newest first. Note what was checked, on which machine, the result, and what
was fixed because of it.

| Date | Version | Check | Result | Notes |
|---|---|---|---|---|
| 2026-11-05 | 1.3.0 | Web UI | ✓ | Two questions answered by the new passages: Swedish, short ("Hur många skepp hade Fenicien i slaget vid Salamis?", 45 s, first words after 32 s), correct with 300 ships from the table `Opposing forces > Achemenid fleet > Table`; English, detailed ("What do Hannibal's portraits and coins show?", 85 s, first words after 63 s), from an image caption and a text passage, correct but opening by saying the sources do not describe it. Sources link to Wikipedia in a new tab. The length choice survived a reload; dark mode and 375 px width fine, no sideways scroll, no console errors, no requests beyond localhost. The page did not change, so the screenshot stands. The Swedish answer wrote "Fönikeien" for Fenicien. |
| 2026-11-05 | 1.3.0 | Clean install | ✓ | Repeated, as a dependency was added. Folder `Documents\juninatt\_clean-130`, cloned from the local repository as the commits were not pushed yet, then the README's steps: clone 1 s, `uv sync` 12 s, `ingest` 77 s (64 articles, all given other names, tables and captions), `index` 6.9 min (4,094 passages), `ask "How many ships did Egypt bring to the Battle of Salamis?"` 78 s, correct with 200 ships from the table. Same machine as before; tools and models already installed. |
| 2026-11-03 | 1.2.0 | Web UI | ✓ | Two questions by another name: Swedish, short ("Vad hände med Svartskäggs skepp?", 39 s, first words after 31 s) and English, detailed ("What happened to Calico Jack's crew?", 53 s, first words after 30 s), both correct with sources linking to Wikipedia in a new tab (Blackbeard, John Rackham). The length choice survived a reload; dark mode and 375 px width fine, no sideways scroll, no console errors, no requests beyond localhost. The page did not change, so the screenshot stands. |
| 2026-11-03 | 1.2.0 | Clean install | ✓ | Repeated, as the index format changed. Folder `Documents\juninatt\_clean-120`, cloned from the local repository as the commits were not pushed yet, then the README's steps: clone 0 s, `uv sync` 14 s, `ingest` 25 s (64 articles, all given other names), `index` 5.3 min (3,354 passages), `ask "Hur dog Svartskägg?"` 72 s, correct with sources on Blackbeard. Same machine as 0.6.0; tools and models already installed. The Swedish answer had small language errors ("løytnant"). |
| 2026-11-01 | 1.1.0 | Web UI | ✓ | Four questions: outside the topics in Swedish, short ("Vem vann fotbolls-VM 2022?", 7.3 s) and English, detailed (first emperor of China, 6.7 s), both declined with no sources; inside the topics in English, detailed (Grace O'Malley, 50 s, first words after 29 s) and Swedish, short (Hayreddin Barbarossa, 44 s, first words after 29 s), both correct with sources linking to Wikipedia. The length choice survived a reload; dark mode and 375 px width fine, no sideways scroll, no console errors, no requests beyond localhost. The Swedish answer had small language errors ("osmanlig", "arvs han"). |
| 2026-11-01 | 1.1.0 | Clean install | – | Not repeated: no dependency, install step or index format changed since 0.6.0, whose clean install stands. |
| 2026-10-28 | 1.0.0 | Test period of 0.6.0 | ✓ | The owner tested 0.6.0 and found no new problems or limits. Since 0.6.0 only descriptions changed, so its clean install, web UI check and scorecard (15 of 16) stand for 1.0.0. |
| 2026-10-28 | 0.6.0 | Web UI | ✓ | Four questions: Swedish short ("Vem var Hannibal?", 44 s) and detailed ("Hur dog Svartskägg?"), English short (Alps, 39 s) and detailed (Anne Bonny, 46 s); first words after 26 to 30 s. Answers streamed in, in the question's language, with sources linking to Wikipedia in a new tab; the length choice survived a reload; dark mode and 375 px width fine, no sideways scroll, no console errors, no requests beyond localhost. "Hur dog Svartskägg?" declined and cited unrelated sources, as listed under known issues. |
| 2026-10-28 | 0.6.0 | Clean install, second try | ✓ | Short folder `Documents\juninatt\_clean-test`, steps as in the README: clone 1 s, `uv sync` 7 s, `ingest` 28 s (64 articles), `index` 4.5 min (3,357 passages), `ask` 64 s with sources, `serve` up in 24 s with the page served. Same machine and caveats as below; the guide's estimate for `index` became "5 to 15 minutes". |
| 2026-10-28 | 0.6.0 | Clean install | ✗ | Clone in a deep folder: `index` failed with `FileNotFoundError` under `transformers`, as the path reached 269 characters and Windows long paths were off. The README now says to clone into a short folder and lists the error under troubleshooting. Windows 11, i5-1145G7, 16 GB; uv, Ollama, Git and the model were already installed, so download times were not measured. |
