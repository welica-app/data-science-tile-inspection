# Decide whether to use a tile inspection model

A tile factory flags tiles for an extra inspection with a simple rule. In this project you compare that rule with a first model on batches the model has never seen, check the costly errors and how each tile finish fares, and recommend to the inspection lead whether a model should be considered.

## The files

| File | What it holds |
|---|---|
| `tile_inspection.ipynb` | The notebook you work in. It loads and checks the data, makes the split and runs the current rule. You check the times, fill in the two input lists, finish the scoring and the group check, make one chart and write the recommendation. |
| `kiln_batches.csv` | One row for each kiln batch: batch ID and date, the 08:00 prediction time, when the kiln readings were logged, the temperature overshoot in degrees C and the glaze pressure range in kPa. |
| `tile_inspections.csv` | One row for each tile, keyed by `tile_id`, with `batch_id` to link it to its batch. It holds the finish, the time of the early screen, the surface score and the thickness error in mm. It also holds the lab score and the reference outcome, both logged at the later reference time. |
| `inspection_plan.json` | The agreed question, the cutoff, the two allowed input sets, the decision rules, and what counts as each error and as the group check. |
| `inspection_starter.py` | Helper code. It loads the files, joins each tile to exactly one batch, splits by whole batch, puts the inputs in a fixed order, fits the logistic regression model, counts the raw errors and draws a basic chart. |
| `requirements.txt` | The one package to install: JupyterLab 4.6.6. The helper code uses only Python's own tools. |

## How to start

Keep these starter files together in the folder where you unzipped the ZIP.

### 1. Google Colab in your browser

The free notebook runs in a web browser with internet access. Sign in with a Google Account. To manage your own account, the minimum age is 13 in most countries and higher in some. If you are under 18 and using a school account, the school must allow Colab and obtain parent or guardian consent. The 18+ rule for Colab's AI features does not affect this project. [Google Account age rules](https://support.google.com/accounts/answer/1350409) · [Colab access rules](https://research.google.com/colaboratory/faq.html)

1. [Open tile_inspection.ipynb in Google Colab](https://colab.research.google.com/github/welica-app/data-science-tile-inspection/blob/main/tile_inspection.ipynb). Choose **File > Save a copy in Drive**, then work in that copy.
2. Click **Connect** and open **Files** on the left. Upload `kiln_batches.csv`, `tile_inspections.csv`, `inspection_plan.json` and `inspection_starter.py` from the unzipped folder. Put all four in the top level of the notebook's session files (`/content`). Upload them again if you reconnect to a new session.
3. Choose **Runtime > Run all**. Colab already has what the notebook needs. When you finish, use **File > Download > Download .ipynb** to save the notebook you will hand in.

### 2. JupyterLab on your computer

This route needs no account. You need internet for the first setup.

1. Install Python 3.13 from https://www.python.org/downloads/ if you do not have it.
2. Open a terminal in the folder that holds these files.
3. On macOS or Linux, type these three commands, one at a time:

   ```sh
   python3.13 -m venv .venv
   .venv/bin/python -m pip install --no-compile -r requirements.txt
   .venv/bin/python -m jupyterlab
   ```

   On Windows, type these three instead:

   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --no-compile -r requirements.txt
   .\.venv\Scripts\python.exe -m jupyterlab
   ```

4. JupyterLab opens in your browser. Open `tile_inspection.ipynb` and choose the Python 3 kernel if you are asked.
For either route, run all cells. You should see 60 batches, 720 tiles, 0 shared batch IDs, the raw counts for the current rule, and `Set A: TODO`, `Set B: TODO` and `Chart: TODO`.

Do your work by editing the notebook and running it again. Keep every file in this folder beside it. When you finish, restart the kernel, run all the cells once more, and save the notebook.
