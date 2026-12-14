// Measurement hooks the test harness reads from `window.__poc`.
export const poc = (window.__poc = { marks: {}, events: [], time_origin: performance.timeOrigin });
export const mark = (name) => (poc.marks[name] = performance.now());
export const log = (msg) => poc.events.push([performance.now(), msg]);
