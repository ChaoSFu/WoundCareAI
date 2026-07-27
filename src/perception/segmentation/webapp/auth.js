const nativeFetch = window.fetch.bind(window);

window.fetch = async (...args) => {
  const response = await nativeFetch(...args);
  const target = typeof args[0] === "string" ? args[0] : args[0]?.url || "";
  const isApiRequest = target.startsWith("/api/") || target.includes("/api/");
  if (response.status === 401 && isApiRequest) {
    const next = encodeURIComponent(`${window.location.pathname}${window.location.search}`);
    window.location.assign(`/login?next=${next}`);
  }
  return response;
};

async function logout() {
  try {
    await fetch("/api/logout", { method: "POST" });
  } finally {
    window.location.assign("/login");
  }
}

document.querySelectorAll("[data-logout]").forEach((button) => {
  button.addEventListener("click", logout);
});
