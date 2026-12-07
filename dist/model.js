// A row of trainable logits per preceding token, with a full-batch gradient step per row.
function tokenize(text) {
  return text.toLowerCase().match(/[\p{L}\p{N}]+|[^\s\p{L}\p{N}]/gu) || [];
}
function pairs(lines) {
  return lines.flatMap(line => line.slice(1).map((next,i) => [line[i],next]));
}
function distribution(row,temperature=1) {
  const max=Math.max(...row);
  const weights=row.map(x=>Math.exp((x-max)/temperature));
  const sum=weights.reduce((a,b)=>a+b,0);
  return weights.map(x=>x/sum);
}
function makeModel(text, sharedVocabulary) {
  const lines=text.split('\n').map(tokenize);
  const vocab=sharedVocabulary ?? [...new Set(lines.flat())];
  const ids=new Map(vocab.map((word,i)=>[word,i]));
  const encode=line=>line.map(x=>ids.get(x));
  const train=pairs(lines.map(encode));
  const held=pairs(['the moon glows','the sun rises'].map(tokenize).map(encode));
  const valid=held.filter(pair=>pair.every(id=>id!==undefined));
  const logits=vocab.map(()=>vocab.map(()=>0));
  const counts=vocab.map(()=>vocab.map(()=>0));
  for(const [a,b] of train) counts[a][b]++;
  return {vocab,ids,train,valid,held,logits,counts,epoch:0,history:[]};
}
function update(m,lambda) {
  m.counts.forEach((counts,i)=>{
    const n=counts.reduce((a,b)=>a+b,0);
    if(!n)return;
    const row=m.logits[i], p=distribution(row);
    for(let j=0;j<row.length;j++)row[j]-=.6*(p[j]-counts[j]/n+lambda*row[j]);
  });
  m.epoch++;
}
function measure(m,pairs) {
  if(!pairs.length)return null;
  const probs=m.logits.map(row=>distribution(row));
  return -pairs.reduce((sum,[a,b])=>sum+Math.log(probs[a][b]),0)/pairs.length;
}
function record(m){m.history.push([measure(m,m.train),measure(m,m.valid)]);}
