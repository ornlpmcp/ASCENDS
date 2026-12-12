# Vendored front-end libraries

Shipped as files so ASCENDS works offline, with no build step. Each file is
byte-identical to the file in the official npm package (checked against the
package's published integrity hash on 2026-12-12).

| File | Package | Version | License | SHA-256 |
|------|---------|---------|---------|---------|
| `htmx-2.0.11.min.js` | `htmx.org` (`dist/htmx.min.js`) | 2.0.11 | 0BSD (`LICENSE-htmx.txt`) | `d6fdc75f204e6bdefa99b69bf1e6d4ac69b8a364f77929f45c13476b4000f717` |
| `plotly-basic-4.3.1.min.js` | `plotly.js-basic-dist-min` | 4.3.1 | MIT (`LICENSE-plotly.txt`) | `ca71d82704e1e7fbc7cd0b8813845b048bbb0f56e4dae66188d2be2dc3f1f9aa` |

`plotly-4.3.1.css` holds the global styles Plotly would otherwise inject as an
inline `<style>` tag (blocked by the Content-Security-Policy). It was extracted
from the bundle's style-rule table; regenerate it when upgrading Plotly.

To upgrade, download the new version from npm, verify it the same way, keep
the version in the file name, and update the `<script>` tags that load it.
