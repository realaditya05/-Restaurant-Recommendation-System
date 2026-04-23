const navToggle = document.querySelector(".nav-toggle");
const navLinks = document.querySelector(".nav-links");

function closeNavigation() {
  if (!navToggle || !navLinks) {
    return;
  }

  navToggle.setAttribute("aria-expanded", "false");
  navLinks.classList.remove("is-open");
}

if (navToggle && navLinks) {
  navToggle.addEventListener("click", () => {
    const isOpen = navLinks.classList.toggle("is-open");
    navToggle.setAttribute("aria-expanded", String(isOpen));
  });

  document.addEventListener("click", (event) => {
    if (!event.target.closest(".navbar")) {
      closeNavigation();
    }
  });

  window.addEventListener("resize", () => {
    if (window.innerWidth > 860) {
      closeNavigation();
    }
  });
}

function initSearchPage() {
  const form = document.getElementById("recommendation-form");
  const input = document.getElementById("restaurant_name");
  const dropdown = document.getElementById("autocomplete");

  if (!form || !input || !dropdown) {
    return;
  }

  const endpoint = input.dataset.autocompleteEndpoint;
  let debounceTimer = null;

  const hideDropdown = () => {
    dropdown.hidden = true;
    dropdown.replaceChildren();
  };

  const selectSuggestion = (value) => {
    input.value = value;
    hideDropdown();
    input.focus();
  };

  document.querySelectorAll("[data-suggestion]").forEach((button) => {
    button.addEventListener("click", () => {
      selectSuggestion(button.dataset.suggestion || "");
    });
  });

  form.addEventListener("submit", (event) => {
    if (!input.value.trim()) {
      event.preventDefault();
      input.classList.add("shake");
      window.setTimeout(() => input.classList.remove("shake"), 350);
      input.focus();
      return;
    }

    const label = form.querySelector(".btn-label");
    const submitButton = form.querySelector('button[type="submit"]');

    if (label) {
      label.textContent = "Loading...";
    }
    if (submitButton) {
      submitButton.disabled = true;
    }
  });

  input.addEventListener("input", () => {
    const query = input.value.trim();
    clearTimeout(debounceTimer);

    if (!endpoint || query.length < 2) {
      hideDropdown();
      return;
    }

    debounceTimer = window.setTimeout(async () => {
      try {
        const response = await fetch(`${endpoint}?q=${encodeURIComponent(query)}`);
        if (!response.ok) {
          hideDropdown();
          return;
        }

        const payload = await response.json();
        const restaurants = Array.isArray(payload.restaurants) ? payload.restaurants : [];

        if (!restaurants.length || input.value.trim() !== query) {
          hideDropdown();
          return;
        }

        dropdown.replaceChildren();

        restaurants.forEach((name) => {
          const option = document.createElement("button");
          option.type = "button";
          option.className = "autocomplete-option";
          option.textContent = name;
          option.setAttribute("role", "option");
          option.addEventListener("click", () => selectSuggestion(name));
          dropdown.appendChild(option);
        });

        dropdown.hidden = false;
      } catch {
        hideDropdown();
      }
    }, 220);
  });

  document.addEventListener("click", (event) => {
    if (!event.target.closest(".search-input-wrap")) {
      hideDropdown();
    }
  });
}

function initResultsSort() {
  const tbody = document.getElementById("results-table-body");
  const sortButtons = document.querySelectorAll(".sort-button");

  if (!tbody || !sortButtons.length) {
    return;
  }

  sortButtons.forEach((button) => {
    button.addEventListener("click", () => {
      const key = button.dataset.sortKey;
      const direction = button.dataset.direction === "asc" ? "desc" : "asc";

      sortButtons.forEach((item) => {
        item.dataset.direction = "";
        item.closest("th")?.setAttribute("aria-sort", "none");
      });

      button.dataset.direction = direction;
      button.closest("th")?.setAttribute(
        "aria-sort",
        direction === "asc" ? "ascending" : "descending"
      );

      const rows = [...tbody.querySelectorAll("tr")];
      rows.sort((first, second) => {
        const left = Number(first.dataset[key]);
        const right = Number(second.dataset[key]);
        return direction === "asc" ? left - right : right - left;
      });

      tbody.append(...rows);
    });
  });
}

initSearchPage();
initResultsSort();
