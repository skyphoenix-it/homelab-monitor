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

console.log('\nScoped recommendation selection and terminal evidence states');
const recommendationContext = {
  AT_ADVISOR_SCOPE: 'ready',
  AT_MODELS: { models: [
    { profileId: 'current', ready: true, enabled: true },
    { profileId: 'offline', ready: false, enabled: true },
  ] },
  Array, Object,
};
vm.createContext(recommendationContext);
vm.runInContext([
  takeFunction('atObject'), takeFunction('atPick'), takeFunction('atProfileById'),
  takeFunction('atCandidateFor'), takeFunction('atEvidenceState'),
].join('\n'), recommendationContext);
const recommendation = {
  status: 'READY', currentProfileId: 'current', recommendedProfileId: 'frontier',
  candidates: [
    { profileId: 'frontier', runtimeKind: 'frontier' },
    { profileId: 'local-fast', runtimeKind: 'local' },
    { profileId: 'local-slow', runtimeKind: 'local' },
  ],
};
recommendationContext.AT_ADVISOR_SCOPE = 'local';
check('Local only chooses the highest-ranked local candidate',
  recommendationContext.atCandidateFor(recommendation).profileId === 'local-fast');
recommendationContext.AT_ADVISOR_SCOPE = 'subscription';
check('Subscription only chooses the highest-ranked frontier candidate',
  recommendationContext.atCandidateFor(recommendation).profileId === 'frontier');
check('DISPUTED survives an empty candidate list',
  recommendationContext.atEvidenceState({ status: 'DISPUTED', currentProfileId: 'current' }, null) === 'DISPUTED');
check('STALE survives an empty candidate list',
  recommendationContext.atEvidenceState({ status: 'STALE', currentProfileId: 'current' }, null) === 'STALE');
check('an unready exact current profile is UNAVAILABLE',
  recommendationContext.atEvidenceState({ status: 'READY', currentProfileId: 'offline' }, null) === 'UNAVAILABLE');

console.log('\nExact capacity benchmark attestation');
const exactAttestation = {
  runtimeProfileId: 'local-coder', modelId: 'coder/model', targetId: 'swap',
  runtimeSnapshotHash: 'a'.repeat(64), hardwareFingerprint: 'aiserver-vulkan', contextWindow: 131072,
};
const attestationContext = { Object, Number };
vm.createContext(attestationContext);
vm.runInContext([takeFunction('atObject'), takeFunction('atCapacityAttestation'), takeFunction('atCapacityAttestationForModel')].join('\n'), attestationContext);
const exactCapacity = {
  profileId: 'local-coder', modelId: 'coder/model', context: 131072,
  measurementRequest: {
    runtime_profile_id: exactAttestation.runtimeProfileId,
    model: exactAttestation.modelId,
    target_id: exactAttestation.targetId,
    runtime_snapshot_hash: exactAttestation.runtimeSnapshotHash,
    hardware_fingerprint: exactAttestation.hardwareFingerprint,
    context_window: exactAttestation.contextWindow,
  },
};
check('exact capacity response produces a validated measurement attestation',
  attestationContext.atCapacityAttestation(exactCapacity).runtimeSnapshotHash === 'a'.repeat(64));
check('profile mismatch invalidates the measurement attestation',
  attestationContext.atCapacityAttestation({ ...exactCapacity, profileId: 'another-profile' }) === null);
check('uppercase or malformed snapshot hashes fail closed',
  attestationContext.atCapacityAttestation({ ...exactCapacity, measurementRequest: { ...exactCapacity.measurementRequest, runtime_snapshot_hash: 'A'.repeat(64) } }) === null);
check('a capacity response for another exact card fails closed',
  attestationContext.atCapacityAttestationForModel(exactCapacity, { profileId: 'local-offline', modelId: 'offline-model' }) === null);

const payloadContext = {
  BENCH_AGENTTEAM_BINDING: exactAttestation, BENCH_CTX: new Set([131072]), Set,
};
vm.createContext(payloadContext);
vm.runInContext(takeFunction('benchAgentTeamPayload'), payloadContext);
const payloadResult = payloadContext.benchAgentTeamPayload({ id: 'swap', capabilities: { perRequestContextControl: true } }, ['coder/model']);
check('benchmark POST preserves the exact AgentTeam binding',
  payloadResult.ok && payloadResult.bindings['coder/model'].runtime_profile_id === 'local-coder'
    && payloadResult.bindings['coder/model'].runtime_snapshot_hash === 'a'.repeat(64));
payloadContext.BENCH_CTX = new Set([65536]);
check('context drift blocks the attested benchmark instead of dropping identity',
  payloadContext.benchAgentTeamPayload({ id: 'swap', capabilities: { perRequestContextControl: true } }, ['coder/model']).ok === false);
const prefillStart = source.indexOf('async function atPrefillCapacityBenchmark(profileId)');
const prefillEnd = source.indexOf('\n}', prefillStart);
check('capacity prefill never starts a benchmark automatically',
  prefillStart >= 0 && !source.slice(prefillStart, prefillEnd).includes('startBench'));

if (failures) {
  console.error(`\n${failures} interaction check(s) failed`);
  process.exit(1);
}
console.log('\nAll AgentTeam view interactions passed.');
