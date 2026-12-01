const test=require("node:test");
const assert=require("node:assert/strict");
const M=require("../docs/markov-math.js");
const close=(a,b,tol=1e-12)=>assert.ok(Math.abs(a-b)<tol,`${a} != ${b}`);
test("exact two-state example and powers",()=>{
  const h=M.history(.2,.3,1,100);
  close(h[1],.8);close(h[2],.7);close(h[100],.6);
  assert.deepEqual(M.power(.2,.3,0),[[1,0],[0,1]]);
  const p=M.power(.2,.3,2);close(p[0][0],.7);close(p[1][0],.45);
  for(const row of p)close(row.reduce((a,b)=>a+b),1);
});
test("periodic, identity, absorbing and oscillatory chains",()=>{
  assert.deepEqual(M.history(1,1,1,4),[1,0,1,0,1]);
  assert.equal(M.diagnostics(1,1,1).convergesFromInitial,false);
  assert.equal(M.diagnostics(1,1,.5).convergesFromInitial,true);
  assert.equal(M.diagnostics(0,0,.7).unique,false);
  assert.deepEqual(M.diagnostics(0,0,.7).absorbing,["A","B"]);
  close(M.diagnostics(0,.3,0).pi,1);
  close(M.diagnostics(.3,0,1).pi,0);
  assert.ok(M.diagnostics(.9,.8,1).lambda<0);
});
test("Monte Carlo repeatability and deterministic boundaries",()=>{
  const a=M.simulate(.2,.3,1,40,5000,42);
  assert.deepEqual(a,M.simulate(.2,.3,1,40,5000,42));
  assert.ok(Math.abs(a[40]-.6)<.04);
  assert.deepEqual(M.simulate(1,1,1,4,100,42),[1,0,1,0,1]);
  assert.deepEqual(M.simulate(0,0,0,4,100,42),[0,0,0,0,0]);
});
test("reject malformed parameters",()=>{
  assert.throws(()=>M.history(-.1,.2,1,3));
  assert.throws(()=>M.power(.2,.3,-1));
  assert.throws(()=>M.simulate(.2,.3,1,3,0,42));
});
test("power and trajectory agree across deterministic parameter grid",()=>{
  for(const a of [0,.01,.3,.9,1])for(const b of [0,.2,.8,1])for(const x of [0,.4,1]){
    const h=M.history(a,b,x,30),p=M.power(a,b,30);
    close(h[30],x*p[0][0]+(1-x)*p[1][0]);
    assert.ok(h.every(v=>v>=-1e-12&&v<=1+1e-12));
  }
});
