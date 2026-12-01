# Spec 37: Discoverability, Search Indexing and Launch

Status: Proposed

Scope boundary: this spec owns how people and search engines find mltreelib: search-engine indexing of the documentation site, page titles and descriptions, a small set of pages aimed at real search intent, an optional custom domain, and the launch and backlink checklist. It changes no model behaviour and no public API. Page content rules (real output, no parallel pages) stay with Spec 18 and Spec 33. Benchmark evidence used in the launch comes from the separate `mltreelib-bench` repository and Spec 36.

## Problem Statement

1. **Google Search Console does not index the sitemap** (maintainer report, 2026-12-01). Without indexing, no other work here matters.
2. **The site itself is technically sound (verified 2026-12-01).** The checks below were made against the live site:
   - `https://jkapila.github.io/mltreelib/sitemap.xml` returns 200, `application/xml`, a valid `urlset` with 69 URLs and ISO `lastmod` dates.
   - The root `robots.txt` allows all crawlers and lists both the site sitemap and a root `sitemap-index.xml` that includes it.
   - Pages carry `rel="canonical"`, and the `google-site-verification` tag is present on the root and on the docs home page.

   So the cause is more likely Search Console property set-up, its known delayed "Couldn't fetch" status, or low site authority than a broken sitemap. The exact Search Console status is not yet recorded.
3. **Weak page signals (verified).**
   - Every page uses the same meta description, "Tree-based machine learning with a Rust core".
   - The version is part of `site_name`, so every title ends in "mltreelib v0.4.20" and all titles change on every release.
   - Several titles are generic: "Home" and "Overview".
4. **Low authority.** The site sits on a `github.io` sub-path with few inbound links. New sub-path sites are often left as "Crawled – currently not indexed".
5. **Search intent lives in business pains, not library names (maintainer decision).** Developer queries such as "partykit python" have almost no volume and bring no clients. **The topic list is frozen** in `references/research/2026-12-02-industry-pain-keyword-consolidation.md`, which uses measured volumes from 2026-11-16:
   - Seven topics already have posts that need optimising: credit scoring, uplift, churn timing, fraud and anomaly review, predictive maintenance, demand and replenishment, clinical decision support.
   - New post: customer segmentation, the largest measured business topic (3,600 US), with an RFM/CLV section. Insurance claims has no measurable volume and moves to the backlog. The inventory post retargets to "safety stock calculation" (1,600 US / 2,400 IN). The India "credit scoring" figure (201k) is consumer intent and is not used.
6. **No post mentions explainable AI (verified 2026-12-02).** "Explainable AI" has 2,400 US and 8,100 India searches a month at low difficulty, and every post is an explainable-AI case.

## Solution

Fix indexing first, then make each page say clearly what it answers, then build authority with evidence and links.

1. **Indexing (no code).** Record the exact Search Console status. Confirm the sitemap sits under a verified property whose prefix matches the URLs exactly. Resubmit it, and request indexing of the home page and the eight target pages with URL Inspection. Add Bing Webmaster Tools (import from Search Console) and IndexNow as a second route.
2. **Page signals.**
   - Every page gets its own `description` (one or two sentences naming the problem and the method).
   - Titles name the problem: "Survival trees in Python · mltreelib", not "Survival".
   - The version is removed from `site_name` and shown only in the header or footer.
3. **Problem recipes, in two places with two jobs.**
   - **Blog post (narrative).** Each frozen topic becomes a post on the maintainer's personal site (jitinkapila.com). It runs: business pain → one model → a summary a decision-maker can read → numbers. It links to the docs recipe, and its call to action points to the maintainer's consultancy (kriyalytics.com).
   - **Docs recipe (runnable).** The matching docs page carries the runnable code and real output. It extends the existing guide for that family (survival, uplift, regression, anomaly, clustering); it is not a parallel page.

   Comparisons with incumbent libraries appear inside those guides where relevant, not as separate pages.
4. **Custom domain (optional, maintainer decision).** Register an at-cost domain (Cloudflare Registrar: about $10/year for `.org`/`.com`, about $12 for `.dev`; avoid `.io` and promotional TLDs that re-price at renewal). Point GitHub Pages at it. Keep `github.io` URLs redirecting, and move the Search Console property using its change-of-address tool.
5. **Authority and launch (checklist; work starts only after the benchmark evidence exists).**
   - A JOSS paper and pyOpenSci review.
   - A conda-forge package.
   - Entries in awesome-python, awesome-rust and the awesome model-tree/interpretable-ML lists.
   - Kaggle notebooks that use mltreelib.
   - The launch post, "A single explainable tree vs LightGBM and TabPFN on TabArena", sent to Show HN, r/MachineLearning, r/rust, This Week in Rust and PyCoder's Weekly.
   - A LinkedIn series with one problem family per post, each linking to its docs page.

## User Stories

1. As a credit-risk lead whose application forms are half blank, I want to see a model that uses missing fields as information instead of imputing them, so that I can judge whether it suits my portfolio.
2. As a marketing lead, I want to know which customers a discount actually changes, with an interval, so that I stop paying people who would buy anyway.
3. As a search engine, I want each page to have a distinct title and description, so that I can index and rank pages separately.
4. As the maintainer, I want indexing status checked from Search Console data, not guessed, so that I fix the real cause.
5. As the maintainer, I want titles that do not change on every release, so that ranking signals accumulate.
6. As a reader arriving from a comparison search, I want an honest comparison with the incumbent library, including where it wins, so that I can choose.
7. As a researcher, I want a citable paper and DOI, so that I can cite mltreelib.
8. As an AI assistant answering a modelling question, I want `llms.txt` and plain page descriptions, so that I can recommend the right page.

## Implementation Decisions

- **Headings for answer engines.** The H1 and most H2s are phrased as the question a reader or an AI assistant would ask ("Which customers does the email actually change?"). The first paragraph under each answers it directly in one or two sentences. Each post names "explainable AI" or "interpretable machine learning" where the model's summary is shown.
- **No new docs pages.** Recipes retitle or extend existing guides (Spec 18 and Spec 33: no parallel pages). Blog posts live off-site and link in.
- **Descriptions live in page front matter.** A docs check fails when a page has no description, when two pages share one, or when a description is over about 160 characters.
- **Site name drops the version.** The version shows in the header or footer only.
- **Comparisons are factual and dated.** Each claim against another library carries the library version and the date checked, and states where the other library wins.
- **The launch waits for evidence.** It does not start until the TabArena default-config result from `mltreelib-bench` is published.
- **No tracking scripts and no new runtime dependencies.** Analytics, if wanted, stay in Search Console and Bing Webmaster Tools.

## Testing Decisions

- A docs check (in the existing `scripts/docs` style) asserts: every page has a unique description of bounded length; no title contains the version string; the sitemap lists every published page and only those.
- Recipe code in the docs runs under the existing `run_snippets.py --check` gate with real output.
- Indexing success is measured, not tested. Record Search Console indexed-page counts on day 0, day 14 and day 30 under Decisions Recorded.

## Out of Scope

- Paid advertising and paid keyword tools.
- Changes to model behaviour or the public API.
- Moving the docs away from GitHub Pages.
- Rewriting the content of pages beyond titles, descriptions and the comparison sections.

## Further Notes

- Keyword evidence came from autocomplete and search-result sampling on 2026-12-01 with no volume data. Treat the ranking as a starting hypothesis and revise it with Search Console query data after 30 days.
- Neighbouring specs: Spec 18 (documentation modernisation), Spec 33 (docs contract), Spec 36 (evidence and summaries).

## Decisions Recorded

- 2026-12-01: keyword strategy targets industry pains, not "R package in Python" queries.
- 2026-12-01: problem-recipe posts live on the personal site (jitinkapila.com); the call to action is the consultancy (kriyalytics.com); the docs stay on a neutral address (github.io now, `mltreelib.org` optional later) so the library does not read as vendor software.
- 2026-12-01: trust is built on benchmark numbers, explainability (coefficients, summaries) and behaviour under constraints; parity with R packages is optional supporting evidence.
- 2026-12-01: maintainer reports the sitemap is not indexed by Search Console; exact status not yet recorded.
