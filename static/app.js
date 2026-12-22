(() => {
  "use strict";

  const MAX_HISTORY_TO_SEND = 8;
  const MAX_SELECTED_GENRES = 5;
  const SAVED_STORAGE_KEY = "folio_saved_books_v1";
  const MAX_SAVED_BOOKS = 100;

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
  /** @type {Array<Record<string, any>>} */
  let savedBooks = loadSavedBooks();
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
  const elFiltersModal = document.getElementById("filters-modal");
  const elFiltersBackdrop = document.getElementById("filters-backdrop");
  const elCloseFilters = document.getElementById("close-filters-btn");
  const elApplyFilters = document.getElementById("apply-filters-btn");
  const elActiveFiltersSummary = document.getElementById("active-filters-summary");
  const elFilterBadge = document.getElementById("filter-count-badge");
  const elClearFilters = document.getElementById("clear-filters-btn");

  const elMinYear = document.getElementById("filter-min-year");
  const elMaxYear = document.getElementById("filter-max-year");
  const elLanguage = document.getElementById("filter-language");
  const elMaxPages = document.getElementById("filter-max-pages");
  const elAvailableOnly = document.getElementById("filter-available-only");
  const elFreeBorrowOnly = document.getElementById("filter-free-borrow-only");

  const elSavedBtn = document.getElementById("saved-btn");
  const elSavedCount = document.getElementById("saved-count-badge");
  const elSavedDrawer = document.getElementById("saved-drawer");
  const elSavedBackdrop = document.getElementById("saved-backdrop");
  const elCloseSaved = document.getElementById("close-saved-btn");
  const elSavedList = document.getElementById("saved-list");
  const elClearSaved = document.getElementById("clear-saved-btn");

  const elSidebarSavedList = document.getElementById("sidebar-saved-list");
  const elSidebarSavedCount = document.getElementById("sidebar-saved-count");
  const elSidebarClearSaved = document.getElementById("sidebar-clear-saved-btn");
  const elSidebarSourcesList = document.getElementById("sidebar-sources-list");
  const elSidebarSourcesCount = document.getElementById("sidebar-sources-count");
  const elExportChat = document.getElementById("export-chat-btn");

  /** @type {Array<{role: string, text: string}>} */
  let transcriptLog = [];

  function isSafeHttpsUrl(value) {
    if (typeof value !== "string") return false;
    try {
      const parsed = new URL(value);
      return parsed.protocol === "https:";
    } catch {
      return false;
    }
  }

  function bookKey(card) {
    const title = String(card.title || "").trim().toLowerCase();
    const author = String(card.author || "").trim().toLowerCase();
    return `${title}::${author}`;
  }

  function loadSavedBooks() {
    try {
      const raw = window.localStorage.getItem(SAVED_STORAGE_KEY);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed.slice(0, MAX_SAVED_BOOKS) : [];
    } catch {
      return [];
    }
  }

  function persistSavedBooks() {
    try {
      window.localStorage.setItem(SAVED_STORAGE_KEY, JSON.stringify(savedBooks));
    } catch {
      // Ignore storage quota or private-mode errors safely.
    }
  }

  function isBookSaved(card) {
    const key = bookKey(card);
    return savedBooks.some((item) => bookKey(item) === key);
  }

  function syncSaveButtons() {
    for (const btn of document.querySelectorAll(".save-book-btn")) {
      const key = btn.getAttribute("data-book-key") || "";
      const active = savedBooks.some((item) => bookKey(item) === key);
      btn.classList.toggle("saved", active);
      btn.setAttribute("aria-pressed", String(active));
      btn.textContent = active ? "Saved ★" : "Save";
    }
  }

  function updateSavedBadge() {
    const count = savedBooks.length;
    elSavedCount.hidden = count === 0;
    elSavedCount.textContent = String(count);
    elClearSaved.hidden = count === 0;
    if (elSidebarSavedCount) elSidebarSavedCount.textContent = String(count);
    if (elSidebarClearSaved) elSidebarClearSaved.hidden = count === 0;
    renderSidebarLibrary();
  }

  function renderSidebarLibrary() {
    if (!elSidebarSavedList) return;
    elSidebarSavedList.textContent = "";
    if (savedBooks.length === 0) {
      const empty = document.createElement("div");
      empty.className = "library-empty";
      empty.textContent = "Click Save on any book card to keep it here.";
      elSidebarSavedList.appendChild(empty);
      return;
    }
    for (const item of savedBooks) {
      const row = document.createElement("div");
      row.className = "side-item";

      const title = document.createElement("h3");
      title.className = "side-item-title";
      title.textContent = item.title || "Untitled";
      row.appendChild(title);

      const sub = document.createElement("p");
      sub.className = "side-item-sub";
      sub.textContent = `by ${item.author || "Unknown"}`;
      row.appendChild(sub);

      const links = document.createElement("div");
      links.className = "side-item-links";
      if (isSafeHttpsUrl(item.borrow_url)) {
        const ol = document.createElement("a");
        ol.href = item.borrow_url;
        ol.target = "_blank";
        ol.rel = "noopener noreferrer";
        ol.textContent = "Open Library ↗";
        links.appendChild(ol);
      }
      if (isSafeHttpsUrl(item.link)) {
        const gb = document.createElement("a");
        gb.href = item.link;
        gb.target = "_blank";
        gb.rel = "noopener noreferrer";
        gb.textContent = "Google Books ↗";
        links.appendChild(gb);
      }
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "side-item-remove";
      remove.textContent = "Remove";
      remove.addEventListener("click", () => {
        const targetKey = bookKey(item);
        savedBooks = savedBooks.filter((b) => bookKey(b) !== targetKey);
        persistSavedBooks();
        updateSavedBadge();
        renderSavedDrawer();
        syncSaveButtons();
      });
      links.appendChild(remove);
      row.appendChild(links);
      elSidebarSavedList.appendChild(row);
    }
  }

  function renderSidebarSources(cards) {
    if (!elSidebarSourcesList || !elSidebarSourcesCount) return;
    elSidebarSourcesList.textContent = "";
    const list = Array.isArray(cards) ? cards : [];
    elSidebarSourcesCount.textContent = String(list.length);
    if (list.length === 0) {
      const empty = document.createElement("div");
      empty.className = "sources-empty";
      const icon = document.createElement("span");
      icon.className = "sources-empty-icon";
      icon.textContent = "↗";
      const text = document.createElement("p");
      text.textContent = "Matched catalog books and verified links will appear here with your answer.";
      empty.appendChild(icon);
      empty.appendChild(text);
      elSidebarSourcesList.appendChild(empty);
      return;
    }
    list.forEach((card, idx) => {
      const row = document.createElement("div");
      row.className = "side-item";
      const title = document.createElement("h3");
      title.className = "side-item-title";
      title.textContent = `#${idx + 1} ${card.title}`;
      row.appendChild(title);
      const sub = document.createElement("p");
      sub.className = "side-item-sub";
      sub.textContent = `by ${card.author}`;
      row.appendChild(sub);
      const links = document.createElement("div");
      links.className = "side-item-links";
      if (isSafeHttpsUrl(card.borrow_url)) {
        const ol = document.createElement("a");
        ol.href = card.borrow_url;
        ol.target = "_blank";
        ol.rel = "noopener noreferrer";
        ol.textContent = card.borrow_status === "public" ? "Read free ↗" : "Borrow free ↗";
        links.appendChild(ol);
      }
      if (isSafeHttpsUrl(card.link)) {
        const gb = document.createElement("a");
        gb.href = card.link;
        gb.target = "_blank";
        gb.rel = "noopener noreferrer";
        gb.textContent = "Google Books ↗";
        links.appendChild(gb);
      }
      if (links.childNodes.length > 0) row.appendChild(links);
      elSidebarSourcesList.appendChild(row);
    });
  }

  function exportTranscript() {
    if (transcriptLog.length === 0) return;
    const content = transcriptLog
      .map((entry) => `${entry.role === "user" ? "You" : "Folio"}:\n${entry.text}`)
      .join("\n\n---\n\n");
    const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "folio-chat-export.txt";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function renderSavedDrawer() {
    elSavedList.textContent = "";
    if (savedBooks.length === 0) {
      const empty = document.createElement("p");
      empty.className = "saved-empty";
      empty.textContent =
        "No saved books yet. Click Save on any recommendation card to build your reading list.";
      elSavedList.appendChild(empty);
      return;
    }

    for (const item of savedBooks) {
      const box = document.createElement("article");
      box.className = "saved-item";

      const title = document.createElement("h3");
      title.className = "saved-item-title";
      title.textContent = item.title || "Untitled";
      box.appendChild(title);

      const author = document.createElement("p");
      author.className = "saved-item-author";
      author.textContent = `by ${item.author || "Unknown"}`;
      box.appendChild(author);

      if (item.why) {
        const why = document.createElement("p");
        why.className = "saved-item-why";
        why.textContent = item.why;
        box.appendChild(why);
      }

      const actions = document.createElement("div");
      actions.className = "saved-item-actions";

      if (isSafeHttpsUrl(item.borrow_url)) {
        const ol = document.createElement("a");
        ol.className = "openlib-link-btn";
        ol.href = item.borrow_url;
        ol.target = "_blank";
        ol.rel = "noopener noreferrer";
        ol.textContent = item.borrow_status === "public" ? "Read free ↗" : "Borrow free ↗";
        actions.appendChild(ol);
      }

      if (isSafeHttpsUrl(item.link)) {
        const gb = document.createElement("a");
        gb.className = "external-link-btn";
        gb.href = item.link;
        gb.target = "_blank";
        gb.rel = "noopener noreferrer";
        gb.textContent = "Google Books ↗";
        actions.appendChild(gb);
      }

      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = "saved-remove-btn";
      removeBtn.textContent = "Remove";
      removeBtn.addEventListener("click", () => {
        const targetKey = bookKey(item);
        savedBooks = savedBooks.filter((b) => bookKey(b) !== targetKey);
        persistSavedBooks();
        updateSavedBadge();
        renderSavedDrawer();
        syncSaveButtons();
      });
      actions.appendChild(removeBtn);

      box.appendChild(actions);
      elSavedList.appendChild(box);
    }
  }

  function toggleSavedBook(card) {
    const key = bookKey(card);
    if (isBookSaved(card)) {
      savedBooks = savedBooks.filter((item) => bookKey(item) !== key);
    } else {
      const entry = {
        title: String(card.title || ""),
        author: String(card.author || ""),
        why: String(card.why || ""),
        link: isSafeHttpsUrl(card.link) ? card.link : null,
        borrow_status: card.borrow_status || "none",
        borrow_url: isSafeHttpsUrl(card.borrow_url) ? card.borrow_url : null,
      };
      savedBooks = [entry, ...savedBooks].slice(0, MAX_SAVED_BOOKS);
    }
    persistSavedBooks();
    updateSavedBadge();
    renderSavedDrawer();
    syncSaveButtons();
  }

  function openSavedDrawer() {
    renderSavedDrawer();
    elSavedDrawer.hidden = false;
    elSavedBackdrop.hidden = false;
    elSavedBtn.setAttribute("aria-expanded", "true");
    elCloseSaved.focus();
  }

  function closeSavedDrawer() {
    elSavedDrawer.hidden = true;
    elSavedBackdrop.hidden = true;
    elSavedBtn.setAttribute("aria-expanded", "false");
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
    const freeBorrowOnly = Boolean(elFreeBorrowOnly.checked);
    const genres = Array.from(selectedGenres);

    return {
      genres,
      min_year: Number.isFinite(minYear) ? minYear : null,
      max_year: Number.isFinite(maxYear) ? maxYear : null,
      language,
      max_pages: Number.isFinite(maxPages) ? maxPages : null,
      available_only: availableOnly,
      free_borrow_only: freeBorrowOnly,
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
      (f.available_only ? 1 : 0) +
      (f.free_borrow_only ? 1 : 0);

    elFilterBadge.hidden = count === 0;
    elFilterBadge.textContent = String(count);

    if (elActiveFiltersSummary) {
      elActiveFiltersSummary.textContent = "";
      const labels = [];
      for (const g of f.genres) labels.push(g);
      if (f.min_year) labels.push(`From ${f.min_year}`);
      if (f.max_year) labels.push(`To ${f.max_year}`);
      if (f.language) labels.push(`Lang: ${f.language.toUpperCase()}`);
      if (f.max_pages) labels.push(`≤ ${f.max_pages} pp`);
      if (f.available_only) labels.push("Available only");
      if (f.free_borrow_only) labels.push("Free borrow");

      elActiveFiltersSummary.hidden = labels.length === 0;
      for (const text of labels) {
        const pill = document.createElement("span");
        pill.className = "active-filter-pill";
        pill.textContent = text;
        elActiveFiltersSummary.appendChild(pill);
      }
    }
  }

  function openFiltersModal() {
    if (!elFiltersModal || !elFiltersBackdrop) return;
    elFiltersModal.hidden = false;
    elFiltersBackdrop.hidden = false;
    elToggleFilters.setAttribute("aria-expanded", "true");
    if (elCloseFilters) elCloseFilters.focus();
  }

  function closeFiltersModal() {
    if (!elFiltersModal || !elFiltersBackdrop) return;
    elFiltersModal.hidden = true;
    elFiltersBackdrop.hidden = true;
    elToggleFilters.setAttribute("aria-expanded", "false");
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

    const saved = isBookSaved(card);
    const saveBtn = document.createElement("button");
    saveBtn.type = "button";
    saveBtn.className = saved ? "save-book-btn saved" : "save-book-btn";
    saveBtn.setAttribute("data-book-key", bookKey(card));
    saveBtn.setAttribute("aria-pressed", String(saved));
    saveBtn.textContent = saved ? "Saved ★" : "Save";
    saveBtn.addEventListener("click", () => toggleSavedBook(card));
    actions.appendChild(saveBtn);

    const moreLike = document.createElement("button");
    moreLike.type = "button";
    moreLike.className = "more-like-btn";
    moreLike.textContent = `More like #${rank}`;
    moreLike.addEventListener("click", () => {
      if (isBusy) return;
      submitMessage(`Recommend books similar to "${card.title}" by ${card.author}`);
    });
    actions.appendChild(moreLike);

    if (isSafeHttpsUrl(card.borrow_url)) {
      const olLink = document.createElement("a");
      olLink.className = "openlib-link-btn";
      olLink.href = card.borrow_url;
      olLink.target = "_blank";
      olLink.rel = "noopener noreferrer";
      olLink.textContent = card.borrow_status === "public" ? "Read free ↗" : "Borrow free ↗";
      actions.appendChild(olLink);
    }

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
      transcriptLog.push({ role: "user", text });
      transcriptLog.push({ role: "assistant", text: formatAssistantHistory(reply, cards) });
      if (cards.length > 0) renderSidebarSources(cards);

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
    transcriptLog = [];
    elMessages.textContent = "";
    elWelcome.hidden = false;
    elInput.value = "";
    renderSidebarSources([]);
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
  if (elExportChat) elExportChat.addEventListener("click", exportTranscript);
  elSavedBtn.addEventListener("click", openSavedDrawer);
  elCloseSaved.addEventListener("click", closeSavedDrawer);
  elSavedBackdrop.addEventListener("click", closeSavedDrawer);
  elClearSaved.addEventListener("click", () => {
    savedBooks = [];
    persistSavedBooks();
    updateSavedBadge();
    renderSavedDrawer();
    syncSaveButtons();
  });
  if (elSidebarClearSaved) {
    elSidebarClearSaved.addEventListener("click", () => {
      savedBooks = [];
      persistSavedBooks();
      updateSavedBadge();
      renderSavedDrawer();
      syncSaveButtons();
    });
  }

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      if (elFiltersModal && !elFiltersModal.hidden) closeFiltersModal();
      if (!elSavedDrawer.hidden) closeSavedDrawer();
    }
  });

  elToggleFilters.addEventListener("click", openFiltersModal);
  if (elCloseFilters) elCloseFilters.addEventListener("click", closeFiltersModal);
  if (elApplyFilters) elApplyFilters.addEventListener("click", closeFiltersModal);
  if (elFiltersBackdrop) elFiltersBackdrop.addEventListener("click", closeFiltersModal);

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
    elFreeBorrowOnly.checked = false;
    updateFilterBadge();
  });

  for (const field of [
    elMinYear,
    elMaxYear,
    elLanguage,
    elMaxPages,
    elAvailableOnly,
    elFreeBorrowOnly,
  ]) {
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
  updateSavedBadge();
  loadGenres();
})();
