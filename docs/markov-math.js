/* XVARNA Markov Lab: exact two-state dynamics and reproducible simulation. */
(function(root,factory){
  const api=factory();
  if(typeof module==="object" && module.exports) module.exports=api;
  else root.MarkovMath=api;
})(typeof globalThis!=="undefined"?globalThis:this,function(){
  "use strict";
  function probability(x){if(!Number.isFinite(x)||x<0||x>1)throw new RangeError("Probability must be in [0,1]");return x}
  function count(n){if(!Number.isSafeInteger(n)||n<0)throw new RangeError("Count must be a nonnegative integer");return n}
  function matrix(a,b){probability(a);probability(b);return [[1-a,a],[b,1-b]]}
  function next(a,b,x){return x*(1-a)+(1-x)*b}
  function history(a,b,x,n){matrix(a,b);probability(x);count(n);const out=[x];for(let i=0;i<n;i++)out.push(next(a,b,out[i]));return out}
  function power(a,b,n){matrix(a,b);count(n);return [history(a,b,1,n)[n],history(a,b,0,n)[n]].map(x=>[x,1-x])}
  function diagnostics(a,b,x){matrix(a,b);probability(x);const lambda=1-a-b,unique=a+b>0,pi=unique?b/(a+b):null;
    const periodic=a===1&&b===1, absorbing=[];
    if(a===0)absorbing.push("A");if(b===0)absorbing.push("B");
    const convergesFromAll=!periodic, convergesFromInitial=!periodic||x===.5;
    let label, explanation;
    if(!unique){label="Identity / two absorbing states";explanation="Every distribution is stationary. Initial mass is preserved; there is no unique stationary law."}
    else if(periodic){label="Period-two chain";explanation=x===.5?"This initial distribution is already stationary, although other initial distributions alternate.":"A unique stationary law exists, but this initial distribution alternates forever."}
    else if(absorbing.length){label="Absorbing chain";explanation="The unique absorbing state receives all limiting mass. The other state is transient."}
    else {label="Irreducible, aperiodic";explanation=lambda<0?"Probability oscillates with decreasing amplitude toward the unique stationary distribution.":"Probability converges to the unique stationary distribution."}
    return {lambda,unique,pi,periodic,absorbing,convergesFromAll,convergesFromInitial,label,explanation,irreducible:a>0&&b>0};
  }
  function random(seed){let state=seed>>>0;return ()=>{state=(state+0x6D2B79F5)>>>0;let z=state;z=Math.imul(z^(z>>>15),z|1);z^=z+Math.imul(z^(z>>>7),z|61);return ((z^(z>>>14))>>>0)/4294967296}}
  function simulate(a,b,x,n,walkers,seed){matrix(a,b);probability(x);count(n);count(walkers);count(seed);if(walkers===0)throw new RangeError("At least one walker required");
    const rng=random(seed),states=new Uint8Array(walkers);let total=0;for(let i=0;i<walkers;i++){states[i]=rng()<x?0:1;total+=states[i]===0?1:0}
    const out=[total/walkers];for(let t=0;t<n;t++){total=0;for(let i=0;i<walkers;i++){const u=rng();if(states[i]===0){if(u<a)states[i]=1}else if(u<b)states[i]=0;total+=states[i]===0?1:0}out.push(total/walkers)}return out}
  return {matrix,next,history,power,diagnostics,simulate};
});
