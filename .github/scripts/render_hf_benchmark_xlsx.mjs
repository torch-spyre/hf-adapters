import { mkdir, readFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';
import { pathToFileURL } from 'node:url';

const [input, destination] = process.argv.slice(2);
const runtime = process.env.HF_BENCH_NODE_RUNTIME
  ?? join(homedir(), '.cache/codex-runtimes/codex-primary-runtime/dependencies/node');
const resolve = createRequire(join(runtime, 'package.json')).resolve;
let artifactTool;
try {
  artifactTool = resolve('@oai/artifact-tool');
} catch {
  throw new Error('Set HF_BENCH_NODE_RUNTIME to the Codex Node runtime containing @oai/artifact-tool');
}
const { SpreadsheetFile, Workbook } = await import(pathToFileURL(artifactTool).href);
const tables = JSON.parse(await readFile(input, 'utf8'));
const workbook = Workbook.create();
const timestamp = 'yyyy-mm-dd hh:mm:ss';

function styleComparison(sheet, rows, headerRow) {
  const headings = rows[0];
  const width = headings.length;
  const headingCount = prefix => headings.filter(heading => heading.startsWith(prefix)).length;
  const prefill = headingCount('Prefill ');
  const generation = headingCount('Generation ');
  const native = headings.includes('TTFT during generation (ms)');
  const traceStart = 4 + prefill + generation;
  const summary = native
    ? 'Median request wall time (ms). TTFT is measured inside the 32-token requests.'
    : 'Mean request wall time by output budget (ms). Token traces use a separate short prompt.';
  const bands = [
    ['Benchmark comparison', '#173858', '#FFFFFF', 17, 29],
    [summary, '#EDF3FA', '#172C46', 11, 22],
    ['Within the same batch and prompt: green = faster, amber = slower. Blank = not measured for that row.', '#F6F8FC', '#38506D', 10, 20],
  ];
  for (const [row, [title, fill, color, size, height]] of bands.entries()) {
    const band = sheet.getRangeByIndexes(row, 0, 1, width);
    band.merge();
    sheet.getCell(row, 0).values = [[title]];
    band.format.fill = fill;
    band.format.font = { name: 'Calibri', bold: row === 0, color, size };
    band.format.rowHeight = height;
  }

  let column = 0;
  for (const [title, span, fill] of [
    ['Configuration', 4, '#2C4665'],
    ['Prefill wall time', prefill, '#355D87'],
    ['Full generation wall time', generation, '#274E78'],
    [native ? 'First token in full generation' : 'Short-prompt token trace', native ? 1 : 3, '#236665'],
  ]) {
    if (!span) continue;
    const group = sheet.getRangeByIndexes(3, column, 1, span);
    if (span > 1) group.merge();
    sheet.getCell(3, column).values = [[title]];
    group.format.fill = fill;
    group.format.font = { name: 'Calibri', bold: true, size: 10, color: '#FFFFFF' };
    group.format.rowHeight = 21;
    column += span;
  }

  const sameShape = new Map();
  for (let index = 1; index < rows.length; index += 1) {
    const row = rows[index];
    const status = sheet.getCell(headerRow + index, 3);
    status.format.fill = row[3] === 'Available' ? '#E7F4E9' : '#FBE9E2';
    status.format.font.bold = true;
    status.format.font.color = row[3] === 'Available' ? '#23604B' : '#933E24';
    if (typeof row[2] === 'number') {
      const key = `${row[1]}:${row[2]}`;
      if (!sameShape.has(key)) sameShape.set(key, []);
      sameShape.get(key).push(index);
    } else {
      const trace = sheet.getRangeByIndexes(headerRow + index, traceStart, 1, 3);
      trace.format.fill = '#DDF1EE';
      trace.format.font.bold = true;
    }
  }
  for (const indices of sameShape.values()) {
    for (let metric = 4; metric < traceStart + Number(native); metric += 1) {
      const values = indices.map(index => rows[index][metric]).filter(value => typeof value === 'number');
      if (new Set(values).size < 2) continue;
      const range = sheet.getRangeByIndexes(headerRow + indices[0], metric, indices.length, 1);
      range.conditionalFormats.add('colorScale', { colors: ['#CDEAD2', '#FFF8DB', '#F7D2AB'] });
    }
  }
}

for (const [name, rows] of Object.entries(tables)) {
  const sheet = workbook.worksheets.add(name);
  const width = rows[0].length;
  const comparison = name === 'Benchmarks';
  const headerRow = comparison ? 4 : 0;
  const body = sheet.getRangeByIndexes(headerRow, 0, rows.length, width);
  body.values = rows;
  body.format.font = { name: 'Calibri', size: 11, color: '#172C46' };
  body.format.rowHeight = 18;
  sheet.showGridLines = false;

  if (name === 'Overview') {
    sheet.getRange('A1:B1').merge();
    sheet.getRange('A:A').format.columnWidth = 30;
    sheet.getRange('B:B').format.columnWidth = 96;
    sheet.getRange(`A2:A${rows.length}`).format.font.bold = true;
    sheet.getRange(`B2:B${rows.length}`).format.wrapText = true;
    sheet.getRange(`B2:B${rows.length}`).format.horizontalAlignment = 'left';
    const created = rows.findIndex(row => row[0] === 'Created (UTC)');
    if (created >= 0) sheet.getCell(created, 1).setNumberFormat(timestamp);
  } else {
    if (rows.length > 1) {
      const table = sheet.tables.add(body, true, name.replaceAll(' ', '') + 'Table');
      table.style = 'TableStyleMedium2';
    }
    for (const [index, title] of rows[0].entries()) {
      const longest = Math.max(...rows.map(row => String(row[index] ?? '').length));
      const comparisonWidth = [38, 9, 19, 15][index] ?? Math.max(19, title.length);
      sheet.getCell(headerRow, index).format.columnWidth = comparison
        ? comparisonWidth : Math.min(62, Math.max(10, longest + 4));
      if (rows.length > 1) {
        const values = sheet.getRangeByIndexes(headerRow + 1, index, rows.length - 1, 1);
        if (/\(ms\)$|tokens\/s$/.test(title)) values.setNumberFormat('#,##0.000');
        if (title.endsWith('(UTC)')) values.setNumberFormat(timestamp);
      }
    }
    sheet.freezePanes.freezeRows(headerRow + 1);
  }

  const header = sheet.getRangeByIndexes(headerRow, 0, 1, width);
  header.format.fill = '#173858';
  header.format.font = { name: 'Calibri', bold: true, color: '#FFFFFF', size: name === 'Overview' ? 16 : 11 };
  header.format.rowHeight = name === 'Overview' ? 30 : 23;
  if (comparison) styleComparison(sheet, rows, headerRow);
}

await mkdir(dirname(destination), { recursive: true });
const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(destination);
