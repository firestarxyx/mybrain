const queryInput = document.getElementById("query-input");
const timeHintInput = document.getElementById("time-hint-input");
const askButton = document.getElementById("ask-button");
const conversationsList = document.getElementById("conversations-list");
const answerContent = document.getElementById("answer-content");

let loadingInterval = null;

function renderConversations(conversations, sourceConversationId) {
  conversationsList.innerHTML = "";
  if (!conversations.length) {
    conversationsList.innerHTML = '<p class="placeholder">No conversations found for this query/time hint.</p>';
    return;
  }

  for (const convo of conversations) {
    const card = document.createElement("div");
    card.className = "conversation-card";
    if (convo.conversation_id === sourceConversationId) {
      card.classList.add("source");
    }

    const header = document.createElement("div");
    header.className = "conversation-card-header";
    const idSpan = document.createElement("span");
    idSpan.textContent = `Conversation ${convo.conversation_id}` + (convo.is_mention_only ? " (mention only)" : "");
    header.appendChild(idSpan);
    if (convo.conversation_id === sourceConversationId) {
      const badge = document.createElement("span");
      badge.className = "source-badge";
      badge.textContent = "likely source";
      header.appendChild(badge);
    }
    card.appendChild(header);

    const messagesDiv = document.createElement("div");
    messagesDiv.className = "conversation-messages";
    let firstInConversationRow = null;
    for (const bubble of convo.bubbles) {
      const row = document.createElement("div");
      row.className = "bubble-row " + (bubble.is_self ? "self" : "other");
      if (!bubble.in_conversation) {
        row.classList.add("buffer");
      } else {
        row.classList.add("in-conversation");
        if (!firstInConversationRow) {
          firstInConversationRow = row;
        }
      }

      if (!bubble.is_self) {
        const senderLabel = document.createElement("div");
        senderLabel.className = "bubble-sender";
        senderLabel.textContent = bubble.sender;
        row.appendChild(senderLabel);
      }

      const bubbleDiv = document.createElement("div");
      bubbleDiv.className = "bubble";
      bubbleDiv.textContent = bubble.text;
      row.appendChild(bubbleDiv);

      messagesDiv.appendChild(row);
    }
    card.appendChild(messagesDiv);

    conversationsList.appendChild(card);

    // Scroll each conversation's message pane to where its own
    // (non-buffer) messages start, so the user sees the retrieved part
    // first instead of 50 messages of unrelated buffer context.
    if (firstInConversationRow) {
      firstInConversationRow.scrollIntoView({ block: "center" });
    }
  }
}

function startLoadingAnswer() {
  let dots = 0;
  answerContent.innerHTML = '<p class="loading">Thinking</p>';
  const p = answerContent.querySelector("p");
  loadingInterval = setInterval(() => {
    dots = (dots + 1) % 4;
    p.textContent = "Thinking" + ".".repeat(dots);
  }, 400);
}

function stopLoadingAnswer() {
  if (loadingInterval) {
    clearInterval(loadingInterval);
    loadingInterval = null;
  }
}

function renderAnswer(answer) {
  stopLoadingAnswer();
  answerContent.innerHTML = "";
  const p = document.createElement("p");
  p.textContent = answer;
  answerContent.appendChild(p);
}

function renderError(message) {
  stopLoadingAnswer();
  answerContent.innerHTML = `<p class="error">${message}</p>`;
}

async function runQuery() {
  const query = queryInput.value.trim();
  if (!query) return;

  askButton.disabled = true;
  conversationsList.innerHTML = '<p class="placeholder">Considering conversations...</p>';
  answerContent.innerHTML = '<p class="placeholder">The answer will appear here.</p>';

  try {
    const retrieveRes = await fetch("/api/query/retrieve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        time_hint: timeHintInput.value.trim(),
      }),
    });

    if (!retrieveRes.ok) {
      const text = await retrieveRes.text();
      throw new Error(`Request failed: ${retrieveRes.status} ${text}`);
    }

    const retrieveData = await retrieveRes.json();

    if (retrieveData.no_data) {
      renderConversations([], null);
      renderAnswer("No data was found for that time range -- try a broader window.");
      return;
    }

    // Conversations render as soon as retrieval is done -- answer
    // generation (the slow part) hasn't started yet at this point.
    renderConversations(retrieveData.conversations, retrieveData.source_conversation_id);
    startLoadingAnswer();

    const answerRes = await fetch("/api/query/answer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ request_id: retrieveData.request_id }),
    });

    if (!answerRes.ok) {
      const text = await answerRes.text();
      throw new Error(`Request failed: ${answerRes.status} ${text}`);
    }

    const answerData = await answerRes.json();
    renderAnswer(answerData.answer);
  } catch (err) {
    renderError(err.message || "Something went wrong.");
  } finally {
    askButton.disabled = false;
  }
}

askButton.addEventListener("click", runQuery);
queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") runQuery();
});
timeHintInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") runQuery();
});

// ---- Calendar time-hint picker ----

const calendarToggleButton = document.getElementById("calendar-toggle-button");
const calendarPopover = document.getElementById("calendar-popover");
const calendarStartInput = document.getElementById("calendar-start-input");
const calendarEndInput = document.getElementById("calendar-end-input");
const calendarPrevMonth = document.getElementById("calendar-prev-month");
const calendarNextMonth = document.getElementById("calendar-next-month");
const calendarMonthLabel = document.getElementById("calendar-month-label");
const calendarGrid = document.getElementById("calendar-grid");
const calendarClearButton = document.getElementById("calendar-clear-button");
const calendarApplyButton = document.getElementById("calendar-apply-button");

const DAY_LABELS = ["S", "M", "T", "W", "T", "F", "S"];

let calendarViewDate = new Date(); // month currently displayed
let rangeStart = null; // Date or null
let rangeEnd = null;   // Date or null
let isDragging = false;

function toISODate(date) {
  const y = date.getFullYear();
  const m = String(date.getMonth() + 1).padStart(2, "0");
  const d = String(date.getDate()).padStart(2, "0");
  return `${y}-${m}-${d}`;
}

function parseISODate(str) {
  if (!str) return null;
  const [y, m, d] = str.split("-").map(Number);
  return new Date(y, m - 1, d);
}

function sameDay(a, b) {
  return a && b && a.getFullYear() === b.getFullYear() &&
    a.getMonth() === b.getMonth() && a.getDate() === b.getDate();
}

function normalizedRange() {
  if (!rangeStart) return [null, null];
  if (!rangeEnd) return [rangeStart, rangeStart];
  return rangeStart <= rangeEnd ? [rangeStart, rangeEnd] : [rangeEnd, rangeStart];
}

function renderCalendarGrid() {
  calendarGrid.innerHTML = "";

  for (const label of DAY_LABELS) {
    const el = document.createElement("div");
    el.className = "calendar-day-label";
    el.textContent = label;
    calendarGrid.appendChild(el);
  }

  const year = calendarViewDate.getFullYear();
  const month = calendarViewDate.getMonth();
  calendarMonthLabel.textContent = calendarViewDate.toLocaleDateString(undefined, {
    month: "long", year: "numeric",
  });

  const firstDay = new Date(year, month, 1);
  const startOffset = firstDay.getDay();
  const daysInMonth = new Date(year, month + 1, 0).getDate();

  const [lo, hi] = normalizedRange();

  for (let i = 0; i < startOffset; i++) {
    const empty = document.createElement("div");
    empty.className = "calendar-day empty";
    calendarGrid.appendChild(empty);
  }

  for (let day = 1; day <= daysInMonth; day++) {
    const date = new Date(year, month, day);
    const cell = document.createElement("div");
    cell.className = "calendar-day";
    cell.textContent = day;

    if (lo && hi && date >= lo && date <= hi) {
      cell.classList.add("in-range");
    }
    if (lo && sameDay(date, lo)) cell.classList.add("range-start");
    if (hi && sameDay(date, hi)) cell.classList.add("range-end");

    cell.addEventListener("mousedown", () => {
      isDragging = true;
      rangeStart = date;
      rangeEnd = date;
      syncManualInputs();
      renderCalendarGrid();
    });
    cell.addEventListener("mouseenter", () => {
      if (isDragging) {
        rangeEnd = date;
        syncManualInputs();
        renderCalendarGrid();
      }
    });
    cell.addEventListener("mouseup", () => {
      isDragging = false;
    });

    calendarGrid.appendChild(cell);
  }
}

document.addEventListener("mouseup", () => {
  isDragging = false;
});

function syncManualInputs() {
  const [lo, hi] = normalizedRange();
  calendarStartInput.value = lo ? toISODate(lo) : "";
  calendarEndInput.value = hi ? toISODate(hi) : "";
}

calendarStartInput.addEventListener("change", () => {
  rangeStart = parseISODate(calendarStartInput.value);
  if (rangeStart && !rangeEnd) rangeEnd = rangeStart;
  renderCalendarGrid();
});
calendarEndInput.addEventListener("change", () => {
  rangeEnd = parseISODate(calendarEndInput.value);
  if (rangeEnd && !rangeStart) rangeStart = rangeEnd;
  renderCalendarGrid();
});

calendarPrevMonth.addEventListener("click", () => {
  calendarViewDate = new Date(calendarViewDate.getFullYear(), calendarViewDate.getMonth() - 1, 1);
  renderCalendarGrid();
});
calendarNextMonth.addEventListener("click", () => {
  calendarViewDate = new Date(calendarViewDate.getFullYear(), calendarViewDate.getMonth() + 1, 1);
  renderCalendarGrid();
});

calendarClearButton.addEventListener("click", () => {
  rangeStart = null;
  rangeEnd = null;
  syncManualInputs();
  renderCalendarGrid();
});

calendarApplyButton.addEventListener("click", () => {
  const [lo, hi] = normalizedRange();
  if (lo && hi) {
    timeHintInput.value = sameDay(lo, hi)
      ? toISODate(lo)
      : `${toISODate(lo)} to ${toISODate(hi)}`;
  }
  calendarPopover.classList.add("hidden");
});

calendarToggleButton.addEventListener("click", (e) => {
  e.stopPropagation();
  calendarPopover.classList.toggle("hidden");
  if (!calendarPopover.classList.contains("hidden")) {
    renderCalendarGrid();
  }
});

document.addEventListener("click", (e) => {
  if (!calendarPopover.contains(e.target) && e.target !== calendarToggleButton) {
    calendarPopover.classList.add("hidden");
  }
});
calendarPopover.addEventListener("click", (e) => e.stopPropagation());

// ---- Tabs ----

const tabBar = document.getElementById("tab-bar");
const tabIngestion = document.getElementById("tab-ingestion");
const tabQuery = document.getElementById("tab-query");
const screenSetup = document.getElementById("screen-setup");
const screenIngestion = document.getElementById("screen-ingestion");
const screenQuery = document.getElementById("screen-query");

function showScreen(name) {
  screenSetup.classList.toggle("active", name === "setup");
  screenIngestion.classList.toggle("active", name === "ingestion");
  screenQuery.classList.toggle("active", name === "query");
  if (name !== "setup") {
    tabIngestion.classList.toggle("active", name === "ingestion");
    tabQuery.classList.toggle("active", name === "query");
  }
}

tabIngestion.addEventListener("click", () => showScreen("ingestion"));
tabQuery.addEventListener("click", () => showScreen("query"));

const PHASE_LABELS = {
  backfill: "Pulling in messages...",
  conversations: "Grouping into conversations...",
  slices: "Building memory slices and embeddings...",
};

function formatElapsed(seconds) {
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}m ${s}s elapsed`;
}

function renderProgressInto(data, phaseEl, countsEl, elapsedEl) {
  phaseEl.textContent = PHASE_LABELS[data.phase] || "Working...";
  countsEl.innerHTML = `
    Messages: ${data.counts.messages}<br/>
    Conversations: ${data.counts.conversations_summarized} / ${data.counts.conversations} summarized<br/>
    Slices: ${data.counts.slices}
  `;
  elapsedEl.textContent = formatElapsed(data.elapsed_seconds);
}

// ---- One-time setup wizard ----

const fullNameInput = document.getElementById("full-name-input");
const preferredNameInput = document.getElementById("preferred-name-input");
const startDateInput = document.getElementById("start-date-input");
const startSetupButton = document.getElementById("start-setup-button");
const setupForm = document.getElementById("setup-form");
const setupProgress = document.getElementById("setup-progress");
const setupError = document.getElementById("setup-error");
const setupProgressPhase = document.getElementById("setup-progress-phase");
const setupProgressCounts = document.getElementById("setup-progress-counts");
const setupProgressElapsed = document.getElementById("setup-progress-elapsed");

let setupPollInterval = null;

async function pollSetupStatus() {
  try {
    const res = await fetch("/api/ingestion/status");
    const data = await res.json();
    renderProgressInto(data, setupProgressPhase, setupProgressCounts, setupProgressElapsed);

    if (data.status === "done") {
      clearInterval(setupPollInterval);
      setupPollInterval = null;
      enterDashboard();
    } else if (data.status === "error") {
      clearInterval(setupPollInterval);
      setupPollInterval = null;
      setupProgress.classList.add("hidden");
      setupError.classList.remove("hidden");
    }
  } catch (err) {
    // Transient fetch failure -- keep polling.
  }
}

async function startSetup() {
  const full_name = fullNameInput.value.trim();
  const preferred_name = preferredNameInput.value.trim();
  const start_date = startDateInput.value;

  if (!full_name || !preferred_name || !start_date) {
    alert("Please fill in your name and a start date.");
    return;
  }

  startSetupButton.disabled = true;

  try {
    const res = await fetch("/api/ingestion/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ full_name, preferred_name, start_date }),
    });
    const data = await res.json();
    if (!data.ok) {
      alert(data.error || "Could not start ingestion.");
      startSetupButton.disabled = false;
      return;
    }

    setupForm.classList.add("hidden");
    setupProgress.classList.remove("hidden");
    setupPollInterval = setInterval(pollSetupStatus, 2000);
    pollSetupStatus();
  } catch (err) {
    alert("Could not reach the server to start ingestion.");
    startSetupButton.disabled = false;
  }
}

startSetupButton.addEventListener("click", startSetup);

// ---- Ingestion dashboard (shown on every visit once setup is done) ----

const statMessages = document.getElementById("stat-messages");
const statConversations = document.getElementById("stat-conversations");
const statDays = document.getElementById("stat-days");
const statsRange = document.getElementById("stats-range");
const ingestionProgress = document.getElementById("ingestion-progress");
const progressPhase = document.getElementById("progress-phase");
const progressCounts = document.getElementById("progress-counts");
const progressElapsed = document.getElementById("progress-elapsed");
const pipelineControls = document.getElementById("pipeline-controls");
const pipelineStatusText = document.getElementById("pipeline-status-text");
const pipelinePauseButton = document.getElementById("pipeline-pause-button");
const pipelineResumeButton = document.getElementById("pipeline-resume-button");

let dashboardPollInterval = null;
let pipelinePollInterval = null;

function formatDateRange(earliest, latest) {
  if (!earliest || !latest) return "";
  const fmt = (iso) => new Date(iso).toLocaleDateString();
  return `${fmt(earliest)} - ${fmt(latest)}`;
}

async function refreshDashboardStats() {
  try {
    const res = await fetch("/api/ingestion/stats");
    const data = await res.json();
    statMessages.textContent = data.message_count;
    statConversations.textContent = data.conversation_count;
    statDays.textContent = data.days_covered;
    statsRange.textContent = formatDateRange(data.earliest, data.latest);
    return data;
  } catch (err) {
    return null;
  }
}

async function pollDashboardIngestion() {
  try {
    const res = await fetch("/api/ingestion/status");
    const data = await res.json();
    renderProgressInto(data, progressPhase, progressCounts, progressElapsed);
    await refreshDashboardStats();

    if (data.status === "done" || data.status === "error") {
      clearInterval(dashboardPollInterval);
      dashboardPollInterval = null;
      ingestionProgress.classList.add("hidden");
      pipelineControls.classList.remove("hidden");
      startPipelinePolling();
    }
  } catch (err) {
    // Transient fetch failure -- keep polling.
  }
}

function renderPipelineStatus(data) {
  pipelineStatusText.classList.remove("live", "paused");
  if (data.paused) {
    pipelineStatusText.textContent = "Paused";
    pipelineStatusText.classList.add("paused");
    pipelinePauseButton.classList.add("hidden");
    pipelineResumeButton.classList.remove("hidden");
  } else {
    pipelineStatusText.textContent = "Live -- pulling in new messages automatically";
    pipelineStatusText.classList.add("live");
    pipelinePauseButton.classList.remove("hidden");
    pipelineResumeButton.classList.add("hidden");
  }
}

async function pollPipelineStatus() {
  try {
    const res = await fetch("/api/pipeline/status");
    const data = await res.json();
    renderPipelineStatus(data);
  } catch (err) {
    // Transient fetch failure -- keep polling.
  }
}

function startPipelinePolling() {
  if (pipelinePollInterval) return;
  pollPipelineStatus();
  pipelinePollInterval = setInterval(() => {
    pollPipelineStatus();
    refreshDashboardStats();
  }, 5000);
}

async function pausePipeline() {
  pipelinePauseButton.disabled = true;
  try {
    await fetch("/api/pipeline/pause", { method: "POST" });
    await pollPipelineStatus();
  } finally {
    pipelinePauseButton.disabled = false;
  }
}

async function resumePipeline() {
  pipelineResumeButton.disabled = true;
  try {
    await fetch("/api/pipeline/resume", { method: "POST" });
    await pollPipelineStatus();
  } finally {
    pipelineResumeButton.disabled = false;
  }
}

pipelinePauseButton.addEventListener("click", pausePipeline);
pipelineResumeButton.addEventListener("click", resumePipeline);

function enterDashboard() {
  tabBar.classList.remove("hidden");
  showScreen("ingestion");
  refreshDashboardStats();
  pipelineControls.classList.remove("hidden");
  startPipelinePolling();
}

// ---- Startup: decide setup vs dashboard vs resume-in-progress ----

(async function init() {
  try {
    const statsRes = await fetch("/api/ingestion/stats");
    const stats = await statsRes.json();

    if (!stats.has_data) {
      showScreen("setup");
      // Still check in case a setup run is already in progress
      // (e.g. page was refreshed mid-run).
      if (stats.ingestion_running) {
        setupForm.classList.add("hidden");
        setupProgress.classList.remove("hidden");
        setupPollInterval = setInterval(pollSetupStatus, 2000);
        pollSetupStatus();
      }
      return;
    }

    enterDashboard();
    if (stats.ingestion_running) {
      pipelineControls.classList.add("hidden");
      ingestionProgress.classList.remove("hidden");
      dashboardPollInterval = setInterval(pollDashboardIngestion, 2000);
      pollDashboardIngestion();
    }
  } catch (err) {
    // Server not reachable yet -- leave the setup screen showing.
    showScreen("setup");
  }
})();
