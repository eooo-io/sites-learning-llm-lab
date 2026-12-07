// Each case has a prediction and a transfer question. The first option in source
// is correct; the renderer rotates answer positions before displaying them.
const checks=[
 {title:'Tokens, targets, and loss',lesson:2,cases:[
  ['Repeated token IDs','tokenize',
   ['Tokenize “the moon sees the sun”. Which two positions get the same ID?','The first and fourth','The second and fifth','The first and fifth','Both positions contain “the”. The tokenizer reuses the vocabulary entry.'],
   ['Now replace the first “the” with “a”. How many distinct tokens are in the line?','Five','Four','Three','The five tokens are now a, moon, sees, the, and sun.']],
  ['Training pairs','pairs',
   ['One line contains “the moon rises”. How many next-token training pairs does it supply?','Two','Three','One','The pairs are the → moon and moon → rises. There is no target beyond the last token on the line.'],
   ['Split it into two lines: “the moon” and “rises”. How many pairs remain?','One','Two','Zero','Only the → moon remains. The lab does not join tokens across the line break.']],
  ['Probability and rank','training-step',
   ['Your target rises from 20% to 31% but still ranks second. What happened to this example’s loss?','It fell','It stayed the same','It rose','Loss is −ln of the target probability. It falls whenever the target becomes more probable, even if its rank stays fixed.'],
   ['The target now falls from 31% to 25% and still ranks second. What changes?','Loss rises','Loss falls','Loss stays fixed until the rank changes','Rank alone hides the drop in probability. −ln(0.25) is larger than −ln(0.31).']],
  ['Gradient direction','training-step',
   ['Five tokens start at 20% each. The target is “rises”. What is the gradient on its logit?','−0.8','+0.2','+0.8','Subtract the target label from the probability: 0.2 − 1 = −0.8. SGD subtracts the gradient, so a positive learning rate raises this score.'],
   ['Use learning rate zero with the same example. Which quantity can still be nonzero?','The gradient','The weight change','The change in the target probability','The gradient comes from the forward pass and the target. The learning rate multiplies it only when updating the weights.']],
  ['Training versus sampling','generate',
   ['You raise temperature after training. What changes immediately?','The sampling distribution for unequal logits','The learned weights','The training corpus','Temperature rescales logits before softmax. For unequal logits, a higher temperature spreads probability more evenly.'],
   ['Start instead with five identical logits. What does doubling temperature do?','All five remain equally likely','The first token becomes more likely','The distribution becomes twice as flat','Equal scores remain equal after rescaling. Each candidate still gets one fifth of the mass.']]
 ]},
 {title:'Generalization and context',lesson:4,cases:[
  ['Validation loss','checkpoints',
   ['Training loss falls, but validation loss rises. Which checkpoint criterion matches the goal of predicting unseen text?','Prefer lower validation loss','Prefer lower training loss','Always prefer the latest epoch','Validation examples are held out from updates, so their loss is evidence for checkpoint selection.'],
   ['Six of eight validation targets gained probability. Could mean validation loss still rise?','Yes, large penalties on the other two can dominate','No, a majority improved','Only if the vocabulary changed','The mean uses −ln(p) for every observed target. A confident miss can outweigh several small gains.']],
  ['Evaluation overlap','training-data',
   ['Adding a counterexample improves the score on an evaluation sentence that is now also in training. What can you conclude?','The model scores that familiar sentence better','Generalization has been established','The learning rate must have increased','The improvement includes a sentence that the edited model practiced.'],
   ['What comparison would better test the effect on new sentences?','Score both models on the same fresh examples','Give only the edited model more epochs','Evaluate both on their own training corpora','Keep the evaluation set and training budget fixed and check performance on unseen examples.']],
  ['Causal context','attention',
   ['Inspect “gate” in “the dog near the gate”. You append “sings” after gate. What happens to the forecast at gate?','It stays the same','It shifts toward sings','It loses access to dog','The causal mask permits information only through the selected position.'],
   ['Change the earlier dog to cat while keeping gate selected. Which representation can change first at gate in the decoder explorer?','The first attention update','The input token ID','The position signal','The token and position of gate are unchanged. The first attention operation can mix in a different earlier value.']]
 ]},
 {title:'Gradients, batches, and order',lesson:5,cases:[
  ['Following the gradient','decoder-step',
   ['The decoder assigns very little probability to the selected target. What sign is the cross-entropy gradient on its logit?','Negative','Positive','Zero','For the target the derivative is p − 1, which is negative while its probability is below one.'],
   ['A particular learned weight has positive gradient. With plain SGD and a positive rate, which way does that weight move?','Down','Up','It must stay fixed','The weight update subtracts learning rate times its own gradient. A logit and an individual weight can have different gradient signs.']],
  ['Averaging two pulls','mini-batch',
   ['A and B give one weight gradients of −6 and +2. What gradient does their equally weighted batch use?','−2','−4','+4','The mean is (−6 + 2) / 2 = −2.'],
   ['Now use two identical copies of A and keep the learning rate fixed. How does the batch update compare with A alone?','The update is identical','It doubles','It cancels out','Averaging the same gradient with itself returns that gradient, coordinate by coordinate.']],
  ['Order and recomputation','training-order',
   ['Swap A and B inside one averaged mini-batch. What happens in this deterministic lab?','The forecast stays the same','The last example wins','The second gradient is recomputed at new weights','Both gradients are evaluated at the starting checkpoint. Their average is invariant to this swap.'],
   ['Now take two sequential steps and reverse the examples. Why can the final forecast differ?','The second gradient uses the updated weights','Softmax randomly changes token IDs','The vocabulary changes on the second step','The first update changes the model on which the second example is evaluated. Even when the winning token stays fixed, its probability can change.']]
 ]}
];
