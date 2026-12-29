# D09: From a paper to a model you can train (Doc Explainer and Modelwright)

Purpose: while reading a research paper, the reader builds the model it describes in Modelwright, adds their own idea as a
second model, trains both and compares them, with the paper's own numbers next to the results. It covers vision, tabular
and language models.

Status: asked for by the owner 2026-12-26. Modelwright's side is listed in
`../modelwright/feature-work/paper-models-2026-12-26/01-requirements.md` and built in parallel; this document is Doc
Explainer's side and the contract between the two.

## 1. Who does what
| Step | Who | How sure |
|---|---|---|
| What the paper says the model is (blocks, sizes, training, data, reported results) | the model, as a **spec** with a quote for each fact | as good as the model |
| That each quote is in the paper, and on which page | the service: a quote not found is dropped and the fact marked "not stated" | certain |
| Facts the paper does not give | the reader fills them in (or accepts the suggested default, marked as such) | the reader decides |
| The graph (Modelwright MGIR) built from the spec | the model, with Modelwright's component catalog in the prompt | as good as the model |
| That the graph is valid | Modelwright's validator; its problems go back to the model for a few repair rounds | certain |
| A variant with the reader's idea | the model changes the baseline graph; validated the same way | as good as the model |
| Training, repeated runs, statistics | Modelwright (experiments, F2 of its list) | certain |

Nothing is trained or sent to Modelwright without a click. A graph that still has problems after the repair rounds is
saved anyway, with the problems listed: the reader fixes it in Modelwright's Studio.

## 2. The pieces
- `core/lab` (a core package: imports only itself and `core.common`):
  - `models.py`: `Spec` (task, inputs, outputs, blocks, training facts, datasets, reported results, open questions),
    `Source(page, quote, stated)`, `LabModel` (a link to a Modelwright graph), `LabExperiment`, `LabError(code, message)`.
  - `spec.py`: which parts of the paper go into the prompt (everything before the references; when too long, the
    abstract and the sections about the model, training and experiments first, up to `lab.max_paper_chars`), the prompt,
    reading the answer, and `verify` (quotes looked for by comparing letters and digits only, as `passage.py` does).
  - `draft.py`: the prompts that turn a spec into an MGIR package and a baseline plus an idea into a variant; the
    compact catalog (component id, ports, parameters with defaults; a few hundred characters each); the repair loop.
    Every node gets `x-source` from the block it was made for; the package gets `x-paper` (contract F3).
  - `store.py`: `lab.db` (specs, models, experiments; per user; removed with the document; never the graphs themselves).
  - `service.py`: `LabService`, the operations below.
  - `ports.py`: `ModelStudio` (the Protocol for Modelwright) and `PaperText` (the paper's paragraphs with pages).
- `orchestrator/modelwright.py`: `HttpModelStudio`, the adapter over Modelwright's REST API (`httpx`), and
  `orchestrator/adapters.py` gets `PaperTextAdapter` over the content store.
- Config (`backend_config.yaml`, section `modelwright`): `url` (default `http://127.0.0.1:8100/api/v1`), `project`,
  `token_env` (the variable that holds a token, when Modelwright has auth on), `timeout_seconds`, `allow_remote`.
  Section `lab`: `max_paper_chars`, `repair_rounds`.

## 3. Privacy
- The paper's text goes only to the reader's chosen model provider, as for chat (`charged_to(user, "lab", doc)`).
- Modelwright gets the graph, the short quotes in `x-source`, and the title and ids of the paper. It is the reader's own
  service: a URL that is not on this computer is refused unless `modelwright.allow_remote: true`.
- Sign-in: when Modelwright has auth on, Doc Explainer's server sends `Authorization: Bearer <token>` and `X-Project-Id`
  (`modelwright.project`) with every request. The token is read from the environment variable named by `modelwright.token_env`
  (`MODELWRIGHT_TOKEN`, normally in `.env`), never from a client, and is never logged. Create it in Modelwright (Access page, a
  personal `lft_` token); building needs the `write` permission (role developer) in the project, experiments `run`.
- `lab_status` asks Modelwright `GET /auth/capabilities` and says, before anything is pressed, whether the token is missing, refused,
  or has a role too low to build or train.
- One token serves the whole Doc Explainer server: every reader of this server acts as that Modelwright user. Fine for one person;
  a token per reader would be a later step.

## 4. API (REST `/v1`, JSON-RPC, both SDK clients)
| Operation | REST | What |
|---|---|---|
| `lab_status` | `GET /lab/status` | Is Modelwright there, what it can do (capabilities, or "unknown" until it has F2) |
| `extract_spec` | `POST /documents/{id}/lab/spec` | Read the paper into a spec (model call); replaces the stored one |
| `get_spec` | `GET /documents/{id}/lab/spec` | The stored spec |
| `update_spec` | `PUT /documents/{id}/lab/spec` | The reader's corrections; a fact the reader sets is `stated: false`, `by_reader: true` |
| `build_model` | `POST /documents/{id}/lab/models` | `role: baseline` from the spec, or `role: variant` with `idea` and `based_on` |
| `lab_models` | `GET /documents/{id}/lab/models` | The paper's models, with a link to open each in the Studio |
| `remove_lab_model` | `DELETE /documents/{id}/lab/models/{model_id}` | Forget the link (the graph stays in Modelwright) |
| `start_experiment` | `POST /documents/{id}/lab/experiments` | Arms = models; seeds, dataset, metric, settings (Modelwright F2) |
| `lab_experiments` | `GET /documents/{id}/lab/experiments` | The paper's experiments |
| `lab_experiment` | `GET /documents/{id}/lab/experiments/{experiment_id}` | Modelwright's result, with the paper's reported numbers |

Errors: `lab_unavailable` (503: Modelwright does not answer, or its URL is refused), `lab_unsupported` (501: this
Modelwright lacks the operation; says to update it), `lab_failed` (502: Modelwright refused a request; its reason is
given), `spec_not_found` (404), `lab_model_not_found` (404), `lab_experiment_not_found` (404).

These calls are synchronous, like summaries: a build is one to four model calls. The app runs them on a worker thread.

## 5. The app (phase 2)
- A "Build the model" action on a paper (toolbar and the paper's menu) opens a Lab panel in the sidebar: the spec as a
  form (each fact with its page link, open questions highlighted), "Create in Modelwright", the models with "Open in
  Studio" and "Add my idea", and experiments (seeds, dataset, metric) with mean, interval and the paper's numbers.
- Clicking a fact's page opens the passage (D08's `show_passage`).

## 5a. Projects: each paper chooses (decided by the owner 2026-12-29)
Modelwright keeps graphs, runs and datasets in projects (`X-Project-Id`). Until now one setting, `modelwright.project`, held for every
paper, and no model remembered where it was made: changing the setting made every earlier model "not found".

- **Each paper has a project.** A paper without a choice gets the project the reader chose last for any paper, else `modelwright.project`.
  Table `paper_projects (user_id, doc_id, project, chosen_at)` in `lab.db`.
- **Each model and experiment remembers its project** (`models.project`, `experiments.project`). Every later call about it (its graph,
  a variant of it, an experiment with it, its Studio link `?project=`) is sent to that project, whatever the paper's project is now.
  Rows from before have no project: they were made in `modelwright.project`, and are read so.
- **An experiment's models must share one project** (Modelwright compares within a project). Otherwise `invalid_params`: "These
  models are in different Modelwright projects (A, B); an experiment compares models of one project."
- **A variant is built in the project of its baseline**, so the two can be compared.
- **Choosing a project** checks it with Modelwright: it must be in the reader's list, with a role that may build (`write`). Otherwise
  `invalid_params` with the role the reader has and what is needed. Moving a paper to another project moves nothing already built.
- The adapter sends the project with each request (`X-Project-Id` per call); `modelwright.project` stays the default for new papers.

API (REST, JSON-RPC, both SDK clients):

| Operation | REST | What |
|---|---|---|
| `lab_projects` | `GET /lab/projects` | The Modelwright projects the token can open: id, name, role, `can_build`, `can_train` |
| `lab_project` | `GET /documents/{id}/lab/project` | The paper's project, and whether the reader chose it (`chosen`) or it is the default |
| `set_lab_project` | `PUT /documents/{id}/lab/project` | `{project}`; checked as above |

App: the Model tab shows "Project: <name> (<role>)" with a list of the reader's projects; projects where the reader cannot build are shown
but not chosen. A model of another project says so beside its name.

Later (owner 2026-12-29): the adapter stays on Modelwright's REST API. Its SDK (`modelwright-sdk`) could replace it once it is on PyPI,
runs on Python 3.10, takes a project per call, and lists projects and capabilities.

## 6. Phases
1. Backend, SDK, tests with a scripted model and a fake Modelwright (this branch).
2. The Lab panel in the app.
3. Experiments live when Modelwright has F2; until then `start_experiment` answers `lab_unsupported`.
