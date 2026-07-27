import { initLegacyAnnotator } from '/static/legacy-annotator.js';

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initLegacyAnnotator, { once: true });
} else {
  initLegacyAnnotator();
}
