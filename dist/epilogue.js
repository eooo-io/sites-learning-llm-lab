const methods=[
 ['A training collection contains “dawn” and “sunrise” together across many passages. The model repeatedly predicts the next token and updates its weights.','Pretraining builds patterns across a collection of text. The trained weights carry into later conversations. An association alone does not guarantee a particular reply.'],
 ['Starting with pretrained weights, train on paired requests and desired replies, including “Give a synonym for dawn” followed by “sunrise”.','Instruction tuning uses examples of how to respond. Its weight updates persist when a new chat uses the tuned model.'],
 ['In a single request, include “Example: dawn → sunrise”, then ask the assistant to follow that pattern.','The example shapes the current forward pass through the prompt. Clear that context and the example is gone. Prompting performed no training update.']
];
const method=document.getElementById('method'), response=document.getElementById('response');
function selectMethod(){document.getElementById('scenario').textContent=methods[method.selectedIndex][0];response.textContent='';}
method.onchange=selectMethod;
for(const button of document.querySelectorAll('[data-pick]')) button.onclick=()=>{
  const correct=button.dataset.pick===(method.selectedIndex===2?'context':'weights');
  response.textContent=(correct?'That matches. ':'Look at what the action changes. ')+methods[method.selectedIndex][1];
};
selectMethod();
