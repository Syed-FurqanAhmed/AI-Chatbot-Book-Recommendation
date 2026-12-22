(() => {
  "use strict";

  const MAX_HISTORY_TO_SEND = 8;
  const MAX_SELECTED_GENRES = 5;

  const AVAILABILITY_LABELS = {
    buy: "Available to buy",
    ebook: "eBook available",
    preview: "Preview available",
    unknown: "Availability unknown",
  };

  /** @type {Array<{role: "user" | "assistant", content: string}>} */
  let conversation = [];
  /** @type {Set<string>} */
  const selectedGenres = new Set();
  let isBusy = false;

  const elMessages = document.getElementById("messages");
  const elWelcome = document.getElementById("welcome-panel");
  const elForm = document.getElementById("chat-form");
  const elInput = document.getElementById("chat-input");
  const elSend = document.getElementById("send-btn");
  const elCharCount = document.getElementById("char-count");
  const elNewChat = document.getElementById("new-chat-btn");
  const elGenreChips = document.getElementById("genre-chips");
  const elToggleFilters = document.getElementById("toggle-filters-btn");
  const elExtraFilters = document.getElementById("extra-filters");
  const elFilterBadge = document.getElementById("filter-count-badge");
  const elClearFilters = document.getElementById("clear-filters-btn");

  const elMinYear = document.getElementById("filter-min-year");
  const elMaxYear = document.getElementById("filter-max-year");
  const elLanguage = document.getElementById("filter-language");
  const elMaxPages = document.getElementById("filter-max-pages");
  const elAvailableOnly = document.getElementById("filter-available-only");

  function isSafeHttpsUrl(value) {
    if (typeof value !== "string") return false;
    try {
      const parsed = new URL(value);
      return parsed.protocol === "https:";
    } catch {
      return false;
    }
  }

  function updateCharCount() {
    const len = elInput.value.length;
    elCharCount.textContent = `${len}/500`;
    elCharCount.classList.toggle("near-limit", len >= 450);
  }

  function autoResizeInput() {
    elInput.style.height = "auto";
    elInput.style.height = `${Math.min(elInput.scrollHeight, 140)}px`;
  }

  function getActiveFilters() {
    const minYear = elMinYear.value.trim() ? Number.parseInt(elMinYear.value, 10) : null;
    const maxYear = elMaxYear.value.trim() ? Number.parseInt(elMaxYear.value, 10) : null;
    const maxPages = elMaxPages.value.trim() ? Number.parseInt(elMaxPages.value, 10) : null;
    const language = elLanguage.value.trim() || null;
    const availableOnly = Boolean(elAvailableOnly.checked);
    const genres = Array.from(selectedGenres);

    return {
      genres,
      min_year: Number.isFinite(minYear) ? minYear : null,
      max_year: Number.isFinite(maxYear) ? maxYear : null,
      language,
      max_pages: Number.isFinite(maxPages) ? maxPages : null,
      available_only: availableOnly,
    };
  }

  function updateFilterBadge() {
    const f = getActiveFilters();
    const count =
      f.genres.length +
      (f.min_year ? 1 : 0) +
      (f.max_year ? 1 : 0) +
      (f.language ? 1 : 0) +
      (f.max_pages ? 1 : 0) +
      (f.available_only ? 1 : 0);

    elFilterBadge.hidden = count === 0;
    elFilterBadge.textContent = String(count);
  }

  function renderGenreChips(genres) {
    elGenreChips.textContent = "";
    for (const genre of genres) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "genre-chip";
      btn.textContent = genre;
      btn.setAttribute("aria-pressed", "false");
      btn.addEventListener("click", () => {
        if (selectedGenres.has(genre)) {
          selectedGenres.delete(genre);
          btn.classList.remove("active");
          btn.setAttribute("aria-pressed", "false");
        } else if (selectedGenres.size < MAX_SELECTED_GENRES) {
          selectedGenres.add(genre);
          btn.classList.add("active");
          btn.setAttribute("aria-pressed", "true");
        }
        updateFilterBadge();
      });
      elGenreChips.appendChild(btn);
    }
  }

  async function loadGenres() {
    try {
      const res = await fetch("/api/genres");
      if (!res.ok) return;
      const data = await res.json();
      if (Array.isArray(data.genres) && data.genres.length > 0) {
        renderGenreChips(data.genres);
      }
    } catch {
      // Chips are optional; fail silently without disrupting chat.
    }
  }

  function createCoverElement(card, rank) {
    const wrap = document.createElement("div");
    wrap.className = "cover-wrap";

    const fallback = document.createElement("div");
    fallback.className = "cover-fallback";
    const initial = (card.title || "B").trim().charAt(0).toUpperCase();
    fallback.textContent = initial;

    if (isSafeHttpsUrl(card.cover)) {
      const img = document.createElement("img");
      img.className = "cover-img";
      img.src = card.cover;
      img.alt = `Cover of ${card.title}`;
      img.loading = "lazy";
      img.referrerPolicy = "no-referrer";
      img.addEventListener("error", () => {
        img.replaceWith(fallback);
      });
      wrap.appendChild(img);
    } else {
      wrap.appendChild(fallback);
    }

    const badge = document.createElement("span");
    badge.className = "rank-badge";
    badge.textContent = `#${rank}`;
    wrap.appendChild(badge);
    return wrap;
  }

  function createBookCard(card, rank) {
    const article = document.createElement("article");
    article.className = "book-card";

    const top = document.createElement("div");
    top.className = "book-card-top";
    top.appendChild(createCoverElement(card, rank));

    const heading = document.createElement("div");
    heading.className = "book-heading";

    const title = document.createElement("h3");
    title.className = "book-title";
    title.textContent = card.title;
    heading.appendChild(title);

    const author = document.createElement("p");
    author.className = "book-author";
    author.textContent = `by ${card.author}`;
    heading.appendChild(author);

    const metaParts = [];
    if (card.published_year) metaParts.push(String(card.published_year));
    if (card.page_count) metaParts.push(`${card.page_count} pp`);
    if (card.language) metaParts.push(card.language.toUpperCase());
    if (metaParts.length > 0) {
      const meta = document.createElement("p");
      meta.className = "book-meta";
      meta.textContent = metaParts.join(" · ");
      heading.appendChild(meta);
    }

    if (Array.isArray(card.genres) && card.genres.length > 0) {
      const genreRow = document.createElement("div");
      genreRow.className = "card-genres";
      for (const g of card.genres.slice(0, 3)) {
        const pill = document.createElement("span");
        pill.className = "card-genre-pill";
        pill.textContent = g;
        genreRow.appendChild(pill);
      }
      heading.appendChild(genreRow);
    }

    top.appendChild(heading);
    article.appendChild(top);

    const why = document.createElement("p");
    why.className = "book-why";
    why.textContent = card.why;
    article.appendChild(why);

    const footer = document.createElement("div");
    footer.className = "book-card-footer";

    const statusKey = Object.prototype.hasOwnProperty.call(AVAILABILITY_LABELS, card.availability)
      ? card.availability
      : "unknown";
    const statusBadge = document.createElement("span");
    statusBadge.className = `availability-badge ${statusKey}`;
    statusBadge.textContent = AVAILABILITY_LABELS[statusKey];
    footer.appendChild(statusBadge);

    const actions = document.createElement("div");
    actions.className = "card-actions";

    const moreLike = document.createElement("button");
    moreLike.type = "button";
    moreLike.className = "more-like-btn";
    moreLike.textContent = `More like #${rank}`;
    moreLike.addEventListener("click", () => {
      if (isBusy) return;
      submitMessage(`Recommend books similar to "${card.title}" by ${card.author}`);
    });
    actions.appendChild(moreLike);

    if (isSafeHttpsUrl(card.link)) {
      const link = document.createElement("a");
      link.className = "external-link-btn";
      link.href = card.link;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = "Google Books ↗";
      actions.appendChild(link);
    }

    footer.appendChild(actions);
    article.appendChild(footer);
    return article;
  }

  function scrollToBottom() {
    window.requestAnimationFrame(() => {
      window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });
    });
  }

  function appendUserBubble(text) {
    elWelcome.hidden = true;
    const row = document.createElement("div");
    row.className = "message-row user";
    const bubble = document.createElement("div");
    bubble.className = "bubble user";
    bubble.textContent = text;
    row.appendChild(bubble);
    elMessages.appendChild(row);
    scrollToBottom();
  }

  function appendThinkingBubble() {
    const row = document.createElement("div");
    row.className = "message-row assistant";
    const bubble = document.createElement("div");
    bubble.className = "bubble assistant thinking-bubble";

    const dots = document.createElement("span");
    dots.className = "dots";
    for (let i = 0; i < 3; i += 1) {
      dots.appendChild(document.createElement("span"));
    }
    const label = document.createElement("span");
    label.textContent = "Finding matching books & checking availability…";
    bubble.appendChild(dots);
    bubble.appendChild(label);
    row.appendChild(bubble);
    elMessages.appendChild(row);
    scrollToBottom();
    return row;
  }

  function appendAssistantResponse(replyText, cards, isError = false) {
    const group = document.createElement("div");
    group.className = "message-group";

    const row = document.createElement("div");
    row.className = "message-row assistant";
    const bubble = document.createElement("div");
    bubble.className = isError ? "bubble assistant error" : "bubble assistant";
    bubble.textContent = replyText;
    row.appendChild(bubble);
    group.appendChild(row);

    if (Array.isArray(cards) && cards.length > 0) {
      const grid = document.createElement("div");
      grid.className = "cards-grid";
      cards.forEach((card, index) => {
        grid.appendChild(createBookCard(card, index + 1));
      });
      group.appendChild(grid);
    }

    elMessages.appendChild(group);
    scrollToBottom();
  }

  function formatAssistantHistory(reply, cards) {
    if (!Array.isArray(cards) || cards.length === 0) return reply;
    const listLines = cards.map((card, idx) => `#${idx + 1} ${card.title} by ${card.author}`);
    return `${reply}\n${listLines.join("\n")}`;
  }

  function setBusy(busy) {
    isBusy = busy;
    elSend.disabled = busy;
    elInput.disabled = busy;
  }

  async function submitMessage(rawText) {
    const text = rawText.trim();
    if (!text || isBusy) return;
    if (text.length > 500) {
      appendAssistantResponse("Please keep your message under 500 characters.", [], true);
      return;
    }

    appendUserBubble(text);
    elInput.value = "";
    updateCharCount();
    autoResizeInput();

    const userMsg = { role: "user", content: text };
    const nextHistory = [...conversation, userMsg].slice(-MAX_HISTORY_TO_SEND);
    const thinkingNode = appendThinkingBubble();
    setBusy(true);

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: nextHistory,
          filters: getActiveFilters(),
        }),
      });

      let payload = {};
      try {
        payload = await response.json();
      } catch {
        payload = {};
      }

      thinkingNode.remove();

      if (!response.ok) {
        const msg =
          typeof payload.error === "string" && payload.error.trim()
            ? payload.error
            : "Something went wrong. Please try again in a moment.";
        appendAssistantResponse(msg, [], true);
        return;
      }

      const reply =
        typeof payload.reply === "string" && payload.reply.trim()
          ? payload.reply
          : "Here are some picks from our catalog.";
      const cards = Array.isArray(payload.cards) ? payload.cards : [];

      appendAssistantResponse(reply, cards, false);

      conversation.push(userMsg);
      conversation.push({
        role: "assistant",
        content: formatAssistantHistory(reply, cards),
      });
      conversation = conversation.slice(-MAX_HISTORY_TO_SEND);
    } catch {
      thinkingNode.remove();
      appendAssistantResponse(
        "Could not reach the server. Please check your connection and try again.",
        [],
        true
      );
    } finally {
      setBusy(false);
      elInput.focus();
    }
  }

  function resetChat() {
    conversation = [];
    elMessages.textContent = "";
    elWelcome.hidden = false;
    elInput.value = "";
    updateCharCount();
    autoResizeInput();
    elInput.focus();
  }

  elForm.addEventListener("submit", (event) => {
    event.preventDefault();
    submitMessage(elInput.value);
  });

  elInput.addEventListener("input", () => {
    updateCharCount();
    autoResizeInput();
  });

  elInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submitMessage(elInput.value);
    }
  });

  elNewChat.addEventListener("click", resetChat);

  elToggleFilters.addEventListener("click", () => {
    const isOpen = !elExtraFilters.hidden;
    elExtraFilters.hidden = isOpen;
    elToggleFilters.setAttribute("aria-expanded", String(!isOpen));
  });

  elClearFilters.addEventListener("click", () => {
    selectedGenres.clear();
    for (const chip of elGenreChips.querySelectorAll(".genre-chip.active")) {
      chip.classList.remove("active");
      chip.setAttribute("aria-pressed", "false");
    }
    elMinYear.value = "";
    elMaxYear.value = "";
    elLanguage.value = "";
    elMaxPages.value = "";
    elAvailableOnly.checked = false;
    updateFilterBadge();
  });

  for (const field of [elMinYear, elMaxYear, elLanguage, elMaxPages, elAvailableOnly]) {
    field.addEventListener("change", updateFilterBadge);
    field.addEventListener("input", updateFilterBadge);
  }

  for (const btn of document.querySelectorAll(".starter-btn")) {
    btn.addEventListener("click", () => {
      const prompt = btn.getAttribute("data-prompt") || "";
      if (prompt) submitMessage(prompt);
    });
  }

  updateCharCount();
  updateFilterBadge();
  loadGenres();
})();
