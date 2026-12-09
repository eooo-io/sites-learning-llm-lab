// Both the reading path and the guided bench use this sequence.
const lessons = [
  {
    title: 'Turn text into training pairs',
    question: 'How can a sentence supply its own answers?',
    explanation: 'Read “the moon rises” and cover the last word. The words you can see are the <strong>context</strong>. The word you covered is the <strong>target</strong> for this example. Another ending might make sense, but “rises” is the one this sentence gives us.',
    example: 'The lab splits the sentence into three <strong>tokens</strong>, or pieces of text, and gives each distinct piece a numeric ID. Our first model is a <strong>bigram</strong> model. It sees just one token at a time, so this line gives it two examples: “the” → “moon” and “moon” → “rises”.',
    tasks: [
      ['tokenize', 'Find the repeated token', 'Look for “the” in the first two lines. Compare its ID each time.'],
      ['pairs', 'Reveal the target', 'Move from example 1 to example 2. Watch “moon” move from the target slot to the input slot.']
    ],
    reflect: 'Why does “rises” have no target of its own at the end of this line?',
    answer: 'Each line is a separate sequence here. There is no following token on this line to pair with “rises”.',
    next: 'You have an input and a target. How does seeing that pair change the next guess?'
  },
  {
    title: 'Teach one prediction',
    question: 'What does it mean for a guess to improve?',
    explanation: 'After “moon”, the bigram model looks up one adjustable <strong>score</strong> for each possible next token. At the start, all five scores tie. Each token gets a 20% chance. The rule that converts scores into probabilities adding up to 100% is called <strong>softmax</strong>.',
    example: 'For “moon” → “rises”, <strong>loss</strong> measures how surprising “rises” was to the model. Giving it more than 20% lowers that loss. A <strong>gradient</strong> tells us how sensitive loss is to each score. For this example, raising the “rises” score reduces loss. The <strong>learning rate</strong> sets the size of the adjustment. With the starting scores and a rate of 0.60, one update takes “rises” from 20% to about 31%. It can still lose a draw, but it is a better guess than before.',
    tasks: [
      ['training-step', 'Watch one score change', 'Choose “moon → rises”. At rate 0.60, select Update once. Read the probability for “rises” before and after, then compare the two loss values. This replay uses a copy of the scores.'],
      ['train', 'Train on all the pairs', 'Leave L2 at zero and select Train 1 epoch. An epoch is one pass over the practice examples. Follow the next link to use these trained scores.'],
      ['generate', 'Use the trained scores', 'Choose “moon” as the starting token. Look at the chance of “rises”, then sample a token. Restart the sequence and sample again. A likely word can still lose a draw.']
    ],
    reflect: 'What changes when you train for an epoch? What changes when you sample a token?',
    answer: 'Training adjusts scores using known targets. Sampling draws from the current probabilities and extends the text. The learned scores stay fixed during that draw.',
    next: 'The model now predicts the practice sentences better. How could you tell whether it learned something useful for a new sentence?'
  },
  {
    title: 'Test what generalizes',
    question: 'When should you stop practicing?',
    explanation: 'Suppose the model has seen “the moon rises” many times. On “the moon glows”, its confidence in “rises” can hurt it. <strong>Generalization</strong> means using patterns from practice to predict text outside the training set.',
    example: 'Set aside some sentences as <strong>validation data</strong>. The model learns from the training sentences, and you use validation loss to compare versions. A saved version of the weights is a <strong>checkpoint</strong>. If practice loss keeps falling while validation loss rises, an earlier checkpoint may serve new examples better.',
    tasks: [
      ['training-data', 'Change what the model sees', 'Compare the chance of “glows” after “moon” with zero and four copies of “the moon glows”. Check whether the evaluation text now overlaps with training.'],
      ['checkpoints', 'Choose when to stop', 'In this separate run, select Train 40 epochs, then Jump to lowest validation loss. Compare that epoch with the final epoch.']
    ],
    reflect: 'Which checkpoint would you keep if the two loss curves disagree? Why?',
    answer: 'I would use the lower validation loss because my goal is to predict unseen text. The lower training loss tells me how well a checkpoint fits examples it has practiced.',
    next: 'Even the best bigram checkpoint sees only the last token. What happens when the clue it needs is several words back?'
  },
  {
    title: 'Use earlier words as context',
    question: 'How can “gate” lead to either “barks” or “purrs”?',
    explanation: 'Read “the dog near the gate” and “the cat near the gate”. Both end in “gate”, so a bigram model must give them the same forecast. You saw a clue earlier in each sentence. An <strong>attention</strong> layer gives a model a way to use that clue.',
    example: 'Each position starts with numbers representing its token. At “gate”, attention assigns a share to each visible position, then mixes the information from those positions in those proportions. Replacing “dog” with “cat” can change the mixture at “gate” and the prediction that follows. A <strong>decoder</strong> uses the text so far to predict the next token.',
    tasks: [
      ['attention', 'Compare the two forecasts', 'Inspect “gate”. In the Original and Edited columns, compare the chance of “barks” when the earlier animal changes from dog to cat.'],
      ['layers', 'Find where the clue enters', 'In the decoder view, compare the state at “gate” before and after the first attention update. Look for the first difference between the sentences.']
    ],
    reflect: 'Why can the state at “gate” differ even though the word and its position are identical?',
    answer: 'The starting representation at “gate” matches in both sentences. The attention update brings information from other positions into that representation, including the animal.',
    next: 'These models already learned how to use context. How does the error on one prediction reach the weights inside a layer?'
  },
  {
    title: 'Follow a gradient backward',
    question: 'Which weights helped make the prediction?',
    explanation: 'In the bigram model, one row of scores made the forecast. In a decoder, several layers of calculations connect the input to the scores. The adjustable numbers inside those layers are its <strong>weights</strong>. On a forward pass, the decoder uses them to predict. Once you supply the target, it can measure loss.',
    example: '<strong>Backpropagation</strong> follows those calculations backward to find how each weight affects loss. A shared weight can receive different signals from two examples. A <strong>mini-batch</strong> averages their gradients at the same starting weights. With two separate updates, the second example encounters weights the first has already changed.',
    tasks: [
      ['decoder-step', 'Trace one example backward', 'Use the dog prefix and “purrs” as its target. Inspect the gradient on the target score, apply one update, and check its probability.'],
      ['mini-batch', 'Combine two examples', 'Compare the two gradients on one weight. If their signs differ, inspect how much of each signal survives averaging.'],
      ['training-order', 'Reverse the order', 'Compare A then B with B then A at the same learning rate. Check the probabilities even if the top token stays the same.']
    ],
    reflect: 'Why can reversing two examples change the result of sequential training?',
    answer: 'The second gradient is calculated using the weights left by the first update. Reversing the examples changes where that second calculation begins.',
    next: 'Now you can run the whole loop and use evidence to choose which trained weights to keep.'
  },
  {
    title: 'Train a decoder from scratch',
    question: 'Which trained model would you keep?',
    explanation: 'Train two decoders on the same examples from identical starting weights. Change only the learning rate. This makes a difference in their learning curves interpretable: both recipes had the same data and the same opportunities to learn.',
    example: 'Use <strong>training loss</strong> to follow practice, then <strong>validation loss</strong> to choose a recipe and checkpoint. Lock in your choice before revealing <strong>test loss</strong>. The test sentences give you a fresh estimate because you have kept them out of both training and selection.',
    tasks: [
      ['capstone', 'Run the comparison', 'Train both recipes, inspect their validation losses, and record why you picked one checkpoint. Then reveal its test result and sample from the weights you kept.']
    ],
    reflect: 'What evidence supports your choice, and what would you still like to test?',
    answer: 'Compare validation loss at the chosen checkpoint with the alternatives. The dog and cat forecasts show what changed on two inputs. The test loss summarizes more examples, though they still come from this small animal-sentence task.'
  }
];
