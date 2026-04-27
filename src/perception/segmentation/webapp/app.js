import { initLegacyAnnotator } from '/static/legacy-annotator.js';

const app = Vue.createApp({
  mounted() {
    initLegacyAnnotator();
  },
});

app.mount('#app');
