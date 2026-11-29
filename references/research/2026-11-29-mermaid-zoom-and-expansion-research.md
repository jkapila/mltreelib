# Mermaid diagram expansion and zoom research

**Date:** 2026-11-29  
**Scope:** Read-only review of the current mltreelib Zensical site and official upstream documentation. No configuration, documentation, JavaScript, CSS, package, or test files changed.

## Finding

The site already renders Mermaid diagrams natively. Its container permits horizontal overflow, but the SVG sizing rules can shrink a large diagram to fit. A scrollbar is not a guarantee of readable text. The current site does not provide a Mermaid-specific fullscreen dialog, pan/zoom controls, or export button.

The repository uses Zensical `0.0.73` (the installed executable and Python metadata agree; `pyproject.toml` allows `>=0.0.67`, and `uv.lock` pins `0.0.73`). `zensical.toml` enables the Mermaid `pymdownx.superfences` custom fence, `navigation.instant`, and two local assets: `medium-zoom.min.js` and `zoom-init.js`. The local zoom initializer selects `img` elements only. It does not select Mermaid `<pre>` or generated `<svg>` elements. `docs/assets/custom.css` sets `.mermaid` to horizontal scrolling and caps `.mermaid svg` at 360px high and 100% width. The generated site confirms Mermaid remains a `<pre class="mermaid">` block and that `zoom-init.js` is loaded.

Therefore, existing raster and standalone SVG illustrations can use the current image lightbox. Mermaid diagrams cannot use it without converting or wrapping them as images. This is separate from the existing Graphviz/static SVG tree assets. The current Mermaid behavior is not evidence that those static SVG assets have Mermaid zoom support.

The current image initializer listens only to `DOMContentLoaded`, while instant
navigation is enabled. Image zoom after a soft navigation therefore needs a
runtime check; source inspection alone does not establish that it is rebound.
The small-text complaint is consistent with the explicit height and width caps
in [custom.css](../../docs/assets/custom.css). Removing those caps globally would
trade small text for large inline layouts. An expanded view can lift the caps
without enlarging every diagram in the article.

## What the supported stack provides

Zensical's official [diagram documentation](https://zensical.org/docs/authoring/diagrams/) states that the shown custom fence is native integration, that Zensical automatically initializes Mermaid, and that it works with instant navigation without extra integration. It documents flowcharts and sequence diagrams, among other types. It does not document a diagram viewer, fullscreen control, pan/zoom toolbar, or SVG export in the generated page. Mermaid frontmatter can change diagram configuration and theme values, but it is not a viewer feature.

Zensical's [customization documentation](https://zensical.org/docs/customization/) supports adding extra CSS and JavaScript. It explicitly requires custom initialization to subscribe to the `document$` observable when `navigation.instant` is enabled, because instant navigation swaps page content without a full browser refresh. This is the supported hook for a future lightweight viewer. A script that only runs on `DOMContentLoaded` is insufficient for diagrams on later instant-navigation pages.

Mermaid's [usage documentation](https://mermaid.js.org/config/usage.html) describes `mermaid.run`, added in Mermaid 10, as the preferred way to render more complex integrations and shows that rendering can be awaited. This matters if a viewer attaches controls to SVG nodes: it must run after Mermaid's asynchronous render, and again after each Zensical `document$` update. Mermaid's [configuration documentation](https://mermaid.js.org/config/configuration.html) covers site-level and diagram-level configuration, but does not define native pan, zoom, fullscreen, or export controls for embedded diagrams.

The [Mermaid user guide](https://mermaid.js.org/intro/getting-started.html) documents the separate Mermaid Live Editor. That editor offers preview and PNG, SVG, and Markdown export. Those capabilities belong to the editor, not to an embedded Zensical page. A practical no-code fallback is to copy a diagram's source into Mermaid Live Editor when a user needs a large inspection or export.

Material for MkDocs is relevant because Zensical follows its theme lineage. Its [diagram documentation](https://github.com/squidfunk/mkdocs-material/blob/master/docs/reference/diagrams.md) likewise documents native Mermaid integration and instant-loading compatibility. It does not add a built-in Mermaid fullscreen or pan/zoom viewer. Its instant navigation documentation explains that content is injected and components are rebound, reinforcing the need for a lifecycle-aware custom script.

## Options and trade-offs

1. **Keep the current behavior.** This has zero risk and preserves the current layout. Readers can use the existing horizontal scrollbar, browser page zoom, or Mermaid Live Editor. It is weak for dense diagrams on phones.
2. **Add a small custom dialog around each Mermaid SVG.** A button or keyboard-accessible “Expand diagram” action could open a focus-trapped overlay. The overlay could provide fit-to-screen, zoom in/out, reset, drag pan, and Escape-to-close. This is the smallest useful site-level enhancement, but it needs lifecycle handling after `document$`, resize and touch testing, focus return, and careful SVG sizing.
3. **Use a third-party Mermaid pan/zoom package.** This reduces interaction code, but adds an asset to audit, maintain, and load under the site's CSP. It can also conflict with Mermaid's generated SVG structure, mobile gestures, or future Mermaid versions. No upstream Mermaid or Zensical source reviewed here establishes such a package as an official integration.
4. **Generate static SVG/PNG from retained Mermaid source.** Static SVG gives crisp print output and works with the image lightbox, subject to its navigation lifecycle. Source maintainability can be preserved if Mermaid remains authoritative and an automated build produces the images. Replacing the source with hand-maintained images would lose that benefit. PNG scales poorly. A blanket conversion adds a generation step and still does not provide diagram-specific pan semantics.

## Accessibility, security, and layout constraints

Any future viewer must expose a real button, a visible focus indicator, keyboard activation, Escape close, and focus return to the triggering control. A modal must announce its label and prevent background interaction while open. Touch users need pinch or explicit controls; drag-only interaction is not enough. Sequence diagrams are inherently temporal and typically read top-to-bottom, so the left-to-right preference applies to future `flowchart LR` diagrams, not automatically to `sequenceDiagram` syntax.

The repository request says all future flowcharts use `flowchart LR` and never `flowchart TD`/`TB`. This research does not edit existing diagrams. Existing source still includes both orientations, so that preference is a future authoring rule rather than current-stack behavior.

Do not lower Mermaid's security setting merely to enable a viewer. Mermaid documents `securityLevel: strict` as the default and says that `loose` or `antiscript` enables more HTML/click behavior. A viewer should manipulate already-rendered SVG and keep strict parsing unless trusted diagram content requires an explicitly reviewed exception. If a third-party script is used, pin and review the asset, and check the deployment CSP and CDN policy.

## Practical minimum recommendation

Given the user's existing readability complaint, the recommended future change
is one small lifecycle-aware, keyboard-accessible “Expand diagram” dialog around
rendered Mermaid SVGs. Keep the compact inline view. Let the expanded view lift
the inline size caps and provide fit-to-screen, reset, zoom controls, wheel/pinch
zoom, drag pan, and Escape close. Add export only if needed. Mermaid Live Editor
is an external fallback when source is available, not an integrated reader
control. Check initial load and instant navigation on desktop and mobile before
adopting a third-party package. No implementation is authorized by this note.

This review used local configuration/assets, generated HTML, and official
documentation. It did not perform browser interaction tests or prove the absence
of viewer features in every upstream version.

## Sources

- [Zensical diagrams](https://zensical.org/docs/authoring/diagrams/) — native Mermaid fence, instant-navigation support, diagram types, and customization.
- [Zensical customization](https://zensical.org/docs/customization/) — extra JavaScript/CSS and `document$` lifecycle guidance.
- [Mermaid usage](https://mermaid.js.org/config/usage.html) — `mermaid.run`, asynchronous rendering, and security levels.
- [Mermaid configuration](https://mermaid.js.org/config/configuration.html) — site, frontmatter, and directive configuration model.
- [Mermaid user guide](https://mermaid.js.org/intro/getting-started.html) — Live Editor preview and PNG/SVG/Markdown export.
- [Material for MkDocs diagrams](https://github.com/squidfunk/mkdocs-material/blob/master/docs/reference/diagrams.md) — upstream theme lineage and instant-loading Mermaid integration.
