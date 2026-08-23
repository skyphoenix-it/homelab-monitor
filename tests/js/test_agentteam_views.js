#!/usr/bin/env node
'use strict';

const fs = require('fs');
const path = require('path');
const vm = require('vm');

const dash = path.join(__dirname, '..', '..', 'static', 'dashboard.html');
const source = fs.readFileSync(dash, 'utf8');

function takeFunction(name) {
  const start = source.indexOf(`\nfunction ${name}(`);
  if (start < 0) throw new Error(`function ${name} not found`);
  const end = source.indexOf('\n}', start);
  if (end < 0) throw new Error(`function ${name} end not found`);
  return source.slice(start + 1, end + 2);
}

let failures = 0;
function check(label, condition) {
  if (condition) console.log(`  ok   ${label}`);
  else { failures += 1; console.log(`  FAIL ${label}`); }
}

console.log('\nAI Models subsection navigation');
const buttons = ['overview', 'advisor', 'operations', 'library'].map(view => ({
  dataset: { aiModelView: view }, classList: { on: false, toggle(_name, on) { this.on = on; } },
  attrs: {}, setAttribute(name, value) { this.attrs[name] = value; },
}));
const panels = ['overview', 'advisor', 'operations', 'library'].map(view => ({
  dataset: { aiModelPanel: view }, hidden: false,
}));
const calls = [];
const stored = {};
const context = {
  AT_VIEW: 'overview', AT_VIEWS: new Set(['overview', 'advisor', 'operations', 'library']),
  localStorage: { setItem(key, value) { stored[key] = value; } },
  document: { querySelectorAll(selector) { return selector.includes('panel') ? panels : buttons; } },
  loadAgentTeamModels(force) { calls.push(['overview', force]); },
  loadAgentTeamRecommendations(force) { calls.push(['advisor', force]); },
  loadAgentTeamOperations(force) { calls.push(['operations', force]); },
  _wireRegistry() { calls.push(['wire-library']); },
  loadRegistry() { calls.push(['library']); },
  renderModels() { calls.push(['render-library']); },
  Set,
};
vm.createContext(context);
vm.runInContext(takeFunction('showAiModelView'), context);
context.showAiModelView('advisor', true);
check('advisor becomes the only visible panel', panels.every(panel => panel.hidden === (panel.dataset.aiModelPanel !== 'advisor')));
check('only the Advisor loader is called', calls.length === 1 && calls[0][0] === 'advisor' && calls[0][1] === true);
check('active subsection is persisted', stored.hl_ai_model_view === 'advisor');
check('native nav exposes aria-current', buttons.find(button => button.dataset.aiModelView === 'advisor').attrs['aria-current'] === 'page');

console.log('\nExpanded evidence preservation');
const details = [{ dataset: { atExpand: 'advisor:coding' }, open: true }, { dataset: { atExpand: 'operation:1' }, open: false }];
const expandedContext = { AT_EXPANDED: new Set(), document: {}, Set };
vm.createContext(expandedContext);
vm.runInContext([takeFunction('atExpandedRemember'), takeFunction('atWireExpanded')].join('\n'), expandedContext);
const host = { querySelectorAll() { return details; } };
expandedContext.atExpandedRemember(host);
details[0].open = false;
expandedContext.atWireExpanded(host);
check('open evidence survives a render', details[0].open === true);
check('closed operation remains closed', details[1].open === false);

console.log('\nVisible-only polling contract');
check('library poll is guarded by its visible subsection', source.includes("if(AT_VIEW==='library'&&D)"));
check('overview poll is separately guarded', source.includes("if(AT_VIEW==='overview')await loadAgentTeamModels(false)"));
check('advisor poll is separately guarded', source.includes("if(AT_VIEW==='advisor')await loadAgentTeamRecommendations(false)"));
check('operations poll is separately guarded', source.includes("if(AT_VIEW==='operations')await loadAgentTeamOperations(false)"));

if (failures) {
  console.error(`\n${failures} interaction check(s) failed`);
  process.exit(1);
}
console.log('\nAll AgentTeam view interactions passed.');
