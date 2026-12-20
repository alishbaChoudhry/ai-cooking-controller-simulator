# AI-Powered Automatic Cooking Controller and Live Simulator

A Streamlit web app that turns a dish request and the user's available ingredients into a structured
cooking plan, validates it, and runs it step by step in a **live simulated cooker**.

> **Software-only prototype.** It controls no physical appliance. Every threshold (250 °C, 100 ml,
> 120 RPM, ...) is a *simulation value*, not a real appliance specification.

**Design principle:** Gemini may recommend; deterministic Python validation and the controller govern execution.

```
User → Planner → Critic → Approval → Controller → Simulator → Dashboard
       (Gemini)  (Gemini + Python)     (Python)     (Python)
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # then put your own key in .env
streamlit run app.py
```

Get a Gemini API key at <https://aistudio.google.com/apikey>. The key is read from the
`GEMINI_API_KEY` environment variable / `.env` file, or from Streamlit secrets. **Never commit it**
(`.env` and `.streamlit/secrets.toml` are git-ignored).

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | – | Gemini API key (required for Planner/Critic/Recovery) |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Model ID. Check <https://ai.google.dev/gemini-api/docs/models> for current IDs |
| `OFFLINE_DEMO_MODE` | `0` | Developer switch, see below |

### Deploy to Streamlit Community Cloud

1. Push the repo to GitHub (without `.env`).
2. Create the app with `app.py` as the entry point.
3. In **App settings → Secrets** paste `GEMINI_API_KEY = "..."` (see `.streamlit/secrets.toml.example`).

## Project structure

```
app.py                        Streamlit UI only (form, review/edit, approval, dashboard, controls)
cooking_controller/
  constants.py                HARD-CODED limits: 250 °C, 100 ml, 0-120 RPM, 6 commands, speeds
  schemas.py                  plan/command/recovery/critic schema + strict structural validation
  validation.py               allergy check, ingredient check, pre-flight simulation, recovery validation
  simulator.py                deterministic temperature / water / stirring / burner / time
  controller.py               execution gate, state machine, safety overrides, recovery limit, resume gate
  planner.py                  3 predefined recipes (+ scaling) and Gemini generation with fallback
  critic.py                   Gemini review + mandatory Python validation
  recovery.py                 Gemini single-action recovery proposal
  gemini_client.py            Gemini API wrapper, strict JSON parsing, one corrective retry
  config.py                   env / .env / Streamlit-secrets loading
recipes/                      khichdi.json, chicken_soup.json, aloo_anday_curry.json
tests/                        pytest suite (no network or API key needed)
```

## Hard-coded safety rules (Python, not AI)

| Rule | Where | Behaviour |
|---|---|---|
| Temperature limit | `schemas.validate_command` | `set_temperature` outside 0-250 °C is rejected |
| **250 °C emergency** | `Controller._check_safety` | reading > 250 °C → burner off, pause, critical fault (checked every tick, before any command) |
| **Low water** | `Controller._check_safety` | water < 100 ml (`LOW_WATER_ML`) → heating off, pause |
| **Allergy block** | `validation.find_allergy_conflicts` | ingredients, add-commands, substitutions and declared allergens; whole-word + alias matching (`milk`→dairy, `eggplant`≠egg). Re-checked by the controller |
| **6-command whitelist** | `schemas.validate_command` | missing / extra / malformed / out-of-range / unknown fields are rejected; re-validated right before each command runs |
| Stirring bound | `schemas.validate_command` | rpm outside 0-120 rejected |
| **Single recovery attempt** | `Controller.run_recovery` | attempt consumed *before* Gemini is called; API error, invalid JSON, rejected or ineffective action all count |
| Resume gate | `Controller.can_resume` | resume only after a safe sensor recheck **and** an explicit user click |
| Execution gate | `Controller.__init__` | Critic approval + Python validation + user approval, bound to the plan's SHA-256 hash (any edit invalidates it) |
| Run once | `Controller._execute_pending` | each command id executes once, even across Streamlit reruns |

Gemini approval can never override a Python rejection, and invalid or unvalidated AI output is never executed.

## Failure policy (PRD 8.3)

| Situation | Behaviour |
|---|---|
| Gemini fails during recipe generation | falls back to a *compatible*, validated predefined recipe, otherwise planning stops with a clear error |
| Invalid JSON | one corrective retry, then rejected |
| Gemini fails in Critic | **no approval** (one retry for API errors) |
| Gemini fails during execution | nothing changes: the controller has no Gemini dependency |
| Gemini fails during recovery | no improvised action; burner stays off, stays paused, asks the user |
| Python validation fails | plan/command rejected, nothing executes |

## Demo guide (PRD section 10)

1. Pick a dish, enter ingredients, servings and allergies, press **Create cooking plan**.
2. Review the plan and Critic report. Python validation must pass.
3. Open **Edit plan**, change a step or command, **Apply edits** – the plan is revalidated, re-reviewed and needs fresh approval. Try an allergen or `launch_rocket` to see the rejection.
4. **Approve plan → Start simulation.**
5. Use Pause / Resume / Stop and the 1x / 5x / **10x (default)** speeds.
6. Sidebar **Fault injection**: *Temperature Spike* and *Low Water* → shutoff, pause, fault banner.
7. **Ask Recovery Agent** (one attempt only). If it fails the system stays paused and offers manual (validated) actions.
8. Sidebar **Simulate Gemini outage** demonstrates AT-12.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The suite covers the PRD acceptance tests that can run offline: AT-01 – AT-12 (recipes, edits/gate, allergy,
invalid commands, ordering, both faults, recovery and its limit, speeds, Gemini failure). AT-13 holds by design
(no persistence; `st.session_state` only). AT-14 (Streamlit Cloud deployment) is a manual check.

## Notes and deliberate choices

* **`OFFLINE_DEMO_MODE=1`** (default 0, shows a red banner): when *no API key is set*, the Gemini Critic gate is
  bypassed so the app can be tried offline. Python validation, safety overrides and user approval remain mandatory.
  It deviates from the PRD gate, so keep it off for the real demo. A simulated outage is never bypassed.
* Low-water protection is active once water has been added or the burner is on. A plan that would heat with too little
  water is rejected *before approval* by a pre-flight dry run on the same simulator.
* Recovery is started by a button (not automatically) so reruns can never trigger duplicate Gemini calls.
* Unavailable ingredients only produce a warning; allergies always block.
* Fault-injection values (275 °C, 60 ml) live in `constants.py`.
* Without a recovery action, a temperature spike never cools because pause freezes time; recovery (e.g. a cooling
  `wait` or `add_water`) or a manual action is needed, by design.
