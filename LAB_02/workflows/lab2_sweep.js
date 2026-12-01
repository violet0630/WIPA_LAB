export const meta = {
  name: 'lab2-kg-sweep',
  description: 'Fan out TransE/TransR link-prediction training configs on the Freebase subgraphs and collect metrics',
  phases: [
    { title: 'Train', detail: 'one agent per configuration; 3 rounds of <=3 to bound RAM' },
  ],
}

const DENSE = 'data/freebase'
const LOOSE = 'data/freebase_loose'
const EPOCHS = 150

const CONFIGS = [
  // round 1
  { exp: 'transe_dim200', data: DENSE, cmd: `python -m src.KG_Link_Prediction_TransE.main_kg --data-dir ${DENSE} --exp transe_dim200 --dim 200 --epochs ${EPOCHS}` },
  { exp: 'transe_dim300', data: DENSE, cmd: `python -m src.KG_Link_Prediction_TransE.main_kg --data-dir ${DENSE} --exp transe_dim300 --dim 300 --epochs ${EPOCHS}` },
  { exp: 'transe_head', data: DENSE, cmd: `python -m src.KG_Link_Prediction_TransE.main_kg --data-dir ${DENSE} --exp transe_head --neg-mode head --epochs ${EPOCHS}` },
  // round 2
  { exp: 'transe_both', data: DENSE, cmd: `python -m src.KG_Link_Prediction_TransE.main_kg --data-dir ${DENSE} --exp transe_both --neg-mode both --epochs ${EPOCHS}` },
  { exp: 'transe_rev', data: DENSE, cmd: `python -m src.KG_Link_Prediction_TransE.main_kg --data-dir ${DENSE} --exp transe_rev --add-reverse --epochs ${EPOCHS}` },
  { exp: 'transr_dim100', data: DENSE, cmd: `python -m src.KG_Link_Prediction_TransE.main_kg --data-dir ${DENSE} --exp transr_dim100 --model transr --epochs ${EPOCHS}` },
  // round 3
  { exp: 'transe_l2', data: DENSE, cmd: `python -m src.KG_Link_Prediction_TransE.main_kg --data-dir ${DENSE} --exp transe_l2 --l2 0.0001 --epochs ${EPOCHS}` },
  { exp: 'loose_dim100', data: LOOSE, cmd: `python -m src.KG_Link_Prediction_TransE.main_kg --data-dir ${LOOSE} --exp loose_dim100 --epochs ${EPOCHS}` },
]

const METRICS_SCHEMA = {
  type: 'object',
  properties: {
    exp: { type: 'string' },
    status: { type: 'string', enum: ['ok', 'failed'] },
    error: { type: 'string' },
    best_epoch: { type: 'number' },
    best_valid_mrr: { type: 'number' },
    test_mr: { type: 'number' },
    test_mrr: { type: 'number' },
    test_hits1: { type: 'number' },
    test_hits3: { type: 'number' },
    test_hits10: { type: 'number' },
    test_mr_raw: { type: 'number' },
    test_mrr_raw: { type: 'number' },
    test_hits10_raw: { type: 'number' },
    notes: { type: 'string' },
  },
  required: ['exp', 'status'],
}

function promptFor(cfg) {
  const metricsPath = `${cfg.data}/runs/${cfg.exp}/metrics.json`
  const logPath = `${cfg.data}/runs/${cfg.exp}/train.log`
  return [
    `You are running ONE training configuration of a knowledge-graph link-prediction lab experiment (TransE/TransR + BPR).`,
    `Working directory (use it exactly, with forward slashes): d:/study/web/实验/LAB_02`,
    ``,
    `Step 1: run this command with the Bash tool and run_in_background=true:`,
    `  cd "d:/study/web/实验/LAB_02" && ${cfg.cmd}`,
    ``,
    `Step 2: the training takes roughly 10-30 minutes. Wait for it by running (foreground, timeout 600000):`,
    `  for i in $(seq 1 19); do sleep 30; [ -f "${metricsPath}" ] && break; done; ls -la "${metricsPath}" 2>/dev/null || tail -8 "${logPath}" 2>/dev/null`,
    `Repeat this wait command (up to 3 more times) until the metrics file exists, checking the log tail each time.`,
    ``,
    `Step 3: when ${metricsPath} exists, Read it (it is JSON). If instead the log shows a crash/traceback, record status failed and paste the last lines of the traceback into error.`,
    ``,
    `Rules: do NOT modify any source files. Do NOT run other experiments. Return the metrics via the structured output tool.`,
  ].join('\n')
}

const run = async (cfg) => {
  const res = await agent(promptFor(cfg), { label: cfg.exp, phase: 'Train', schema: METRICS_SCHEMA })
  return res
}

const results = []
const rounds = [[CONFIGS[0], CONFIGS[1], CONFIGS[2]], [CONFIGS[3], CONFIGS[4], CONFIGS[5]], [CONFIGS[6], CONFIGS[7]]]
for (const round of rounds) {
  const r = await parallel(round.map(c => () => run(c)))
  results.push(...r.filter(Boolean))
  log(`round complete: ${results.length}/${CONFIGS.length} configs done`)
}
return results
