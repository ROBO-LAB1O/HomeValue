// Cache the views and form controls so all page transitions stay in one place.
const landingView = document.querySelector("#landing-view");
const formView = document.querySelector("#form-view");
const resultView = document.querySelector("#result-view");
const startButton = document.querySelector("#start-button");
const backButton = document.querySelector("#back-home");
const anotherButton = document.querySelector("#another-button");
const propertyForm = document.querySelector("#property-form");
const mainFields = document.querySelector("#main-fields");
const advancedFields = document.querySelector("#advanced-fields");
const advancedSection = document.querySelector("#advanced-section");
const estimateButton = document.querySelector("#estimate-button");
const formStatus = document.querySelector("#form-status");
const estimateAmount = document.querySelector("#estimate-amount");
const estimateContext = document.querySelector("#estimate-context");
const submittedDetails = document.querySelector("#submitted-details");
const submittedCount = document.querySelector("#submitted-count");
const regionLabel = document.querySelector("#region-label");

let formSchema = null;

// Show one application view at a time and return keyboard focus to its heading.
function showView(view) {
  landingView.hidden = view !== "landing";
  formView.hidden = view !== "form";
  resultView.hidden = view !== "result";
  window.scrollTo({ top: 0, behavior: "smooth" });
}

// Add one model-derived form control using labels, options, and limits from the backend.
function createField(field) {
  const wrapper = document.createElement("div");
  wrapper.className = "field";
  wrapper.dataset.field = field.key;

  const label = document.createElement("label");
  label.htmlFor = `field-${field.key}`;
  label.textContent = field.label;
  if (!field.required) {
    const optional = document.createElement("span");
    optional.className = "optional-label";
    optional.textContent = "Optional";
    label.append(" ", optional);
  } else {
    const required = document.createElement("span");
    required.className = "required-mark";
    required.textContent = " *";
    label.append(required);
  }
  wrapper.append(label);

  let control;
  if (field.type === "select") {
    control = document.createElement("select");
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.textContent = field.required ? "Choose an option" : "Use model baseline";
    placeholder.disabled = field.required;
    placeholder.selected = true;
    control.append(placeholder);

    for (const choice of field.options) {
      const option = document.createElement("option");
      option.value = choice.value;
      option.textContent = choice.label;
      control.append(option);
    }
    if (field.required) {
      control.value = "";
    }
  } else {
    control = document.createElement("input");
    control.type = "number";
    control.inputMode = field.integer ? "numeric" : "decimal";
    control.step = field.integer ? "1" : "any";
    if (field.min !== null) {
      control.min = String(field.min);
    }
    if (field.max !== null) {
      control.max = String(field.max);
    }
    control.placeholder = field.unit ? `Enter ${field.unit}` : "Enter a value";
  }

  control.id = `field-${field.key}`;
  control.name = field.key;
  control.required = field.required;
  control.autocomplete = "off";
  wrapper.append(control);

  if (field.unit || field.help) {
    const help = document.createElement("span");
    help.className = "field-help";
    help.textContent = [field.help, field.unit && !field.help.includes(field.unit) ? field.unit : ""]
      .filter(Boolean)
      .join(" ");
    wrapper.append(help);
  }
  return wrapper;
}

// Render the required essentials separately from the remaining supported optional features.
function renderForm(schema) {
  formSchema = schema;
  regionLabel.textContent = `${schema.region.toUpperCase()} MODEL`;
  for (const field of schema.fields) {
    const container = field.group === "main" ? mainFields : advancedFields;
    container.append(createField(field));
  }
}

// Fetch the actual trained-model feature schema instead of assuming frontend columns.
async function loadSchema() {
  try {
    const response = await fetch("/api/schema");
    const schema = await response.json();
    if (!response.ok) {
      throw new Error(schema.error || "Could not load the supported property details.");
    }
    renderForm(schema);
  } catch (error) {
    startButton.disabled = true;
    startButton.textContent = "Property form unavailable";
    formStatus.textContent = error.message || "Could not connect to HomeValue.";
    formStatus.classList.add("is-error");
  }
}

// Convert a user-facing field value into its readable label for the result summary.
function displayValue(field, rawValue) {
  if (field.type === "select") {
    const option = field.options.find((item) => item.value === rawValue);
    return option ? option.label : String(rawValue);
  }
  const formatted = new Intl.NumberFormat(undefined, {
    maximumFractionDigits: field.integer ? 0 : 2,
  }).format(Number(rawValue));
  return field.unit ? `${formatted} ${field.unit}` : formatted;
}

// Present the estimate and a summary of supplied details using safe text-only DOM updates.
function renderResult(response, values) {
  const currency = response.currency || "USD";
  estimateAmount.textContent = new Intl.NumberFormat(undefined, {
    style: "currency",
    currency,
    maximumFractionDigits: 0,
  }).format(response.prediction);
  estimateContext.textContent =
  `A model-based estimate for a home in ${response.region}. Optional details use the model's saved training baseline.`;

  submittedDetails.replaceChildren();
  const fieldsByKey = new Map(formSchema.fields.map((field) => [field.key, field]));
  const usedEntries = Object.entries(values).filter(
    ([key, value]) => value !== "" && fieldsByKey.has(key),
  );
  submittedCount.textContent = `${usedEntries.length} details`;

  for (const [key, rawValue] of usedEntries) {
    const field = fieldsByKey.get(key);
    const term = document.createElement("dt");
    const description = document.createElement("dd");
    term.textContent = field.label;
    description.textContent = displayValue(field, rawValue);
    submittedDetails.append(term, description);
  }
}

// Return to the top of the property form with previous entries cleared for a fresh estimate.
function resetEstimate() {
  propertyForm.reset();
  advancedSection.open = false;
  formStatus.textContent = "";
  formStatus.classList.remove("is-error");
  showView("form");
}

// Move from the landing introduction into the model-generated property form.
startButton.addEventListener("click", () => {
  if (formSchema) {
    showView("form");
    document.querySelector("#field-Neighborhood")?.focus();
  }
});
backButton.addEventListener("click", () => showView("landing"));
anotherButton.addEventListener("click", resetEstimate);

// Validate form entries, request one JSON estimate, and show actionable server errors.
propertyForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!propertyForm.reportValidity()) {
    return;
  }

  const values = {};
  for (const [key, rawValue] of new FormData(propertyForm).entries()) {
    if (rawValue === "") {
      continue;
    }
    const field = formSchema.fields.find((item) => item.key === key);
    values[key] = field.type === "number" ? Number(rawValue) : rawValue;
  }

  estimateButton.disabled = true;
  estimateButton.classList.add("is-loading");
  formStatus.classList.remove("is-error");
  formStatus.textContent = "Considering your property details…";

  try {
    const response = await fetch("/api/estimate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ details: values }),
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(
        result.error || result.detail || "The estimate could not be calculated.",
      );
    }
    renderResult(result, values);
    showView("result");
  } catch (error) {
    formStatus.textContent = error.message || "Could not reach the HomeValue server.";
    formStatus.classList.add("is-error");
  } finally {
    estimateButton.disabled = false;
    estimateButton.classList.remove("is-loading");
  }
});

// Load the field definitions as soon as the page is ready.
loadSchema();
