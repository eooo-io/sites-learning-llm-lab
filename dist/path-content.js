// The course follows the existing bench order. Additional decoder experiments
// are substeps of the last module rather than a second, competing curriculum.
const coursePath = [
  {
    slug: 'tokenize', title: 'Turn text into tokens',
    summary: 'Give each distinct piece of text a reusable ID.',
    explanation: "Two lines begin with \u201cthe\u201d. Predict whether both copies will get the same number.",
    tasks: [["tokenize", "Find a repeated word", "Compare the IDs under the first two copies of \u201cthe\u201d. Then change the last \u201csun\u201d to \u201cmoon\u201d. Which existing ID does the edited word get?"]],
    concept: "Each piece of text here is a token. Its ID points to an entry in the vocabulary. Reusing the same word reuses its entry.",
    reflect: 'If “the” appears three times, how many different IDs does it get?',
    answer: 'One. All three positions use the same vocabulary entry.',
    bridge: 'The model can now look up a token. Next, give it something to predict.'
  },
  {
    slug: 'pairs', title: 'Build training pairs',
    summary: 'Turn a sentence into inputs and next-token targets.',
    explanation: "Read the first line. If you start at its second word, which word comes immediately after it?",
    tasks: [["pairs", "Move forward one place", "On the example text, compare \u201cthe \u2192 moon\u201d with \u201cmoon \u2192 rises\u201d. Press Move one word and watch the Input and Target labels slide along the sentence. Which word switched from the right side to the left? If you edited the line, follow its own words."]],
    concept: "The word on the left is the input and its neighbor is the target. A three-word line supplies two adjacent pairs. Four such lines supply eight. The slider only selects an example. Learning starts in the next module.",
    reflect: lessons[0].reflect, answer: lessons[0].answer,
    bridge: 'You have an input and a target. Next, use one pair to improve a prediction.'
  },
  {
    slug: 'training-step', title: 'Follow one weight update',
    summary: 'Watch one known target change scores, probabilities, and loss.',
    explanation: 'The model has seen “moon” followed by “rises”. Before you press anything, predict whether showing it this example once will make “rises” more likely or less likely.',
    tasks: [['training-step', 'Change one prediction', 'With “moon → rises” selected, press Update once. Read just the target probability before and after. Did it move the way you predicted? If you edited the example text earlier, use the displayed pair and predict what will happen to its target instead.']],
    concept: 'An update changes adjustable numbers called weights. Here those weights are scores for possible next tokens. Softmax turns those scores into probabilities. Loss measures how surprising the target is to the model, so a higher target probability means lower loss. A gradient tells us which direction changes loss, and the learning rate controls how big a step we take.',
    reflect: 'Does “rises” have to become the top prediction for its loss to fall?',
    answer: 'No. The loss is lower whenever the model assigns “rises” a higher probability, regardless of its rank.',
    bridge: 'One pair gives the model one adjustment. Next, train on all the practice pairs.'
  },
  {
    slug: 'train', title: 'Train on the whole corpus',
    summary: 'Run an epoch and compare practice loss with held-out loss.',
    explanation: 'One update used a single example. What if the model learns from all the practice pairs? Predict whether its average loss on those pairs will go up or down.',
    tasks: [['train', 'Make one pass through the practice pairs', 'Note the Practice loss. Press Train 1 epoch once and read Practice loss again. Did it move the way you expected? Continue to the next module to sample from these same trained scores.']],
    concept: 'A pass through the practice examples is an epoch. Practice loss measures how surprising the actual next tokens were on those examples. Held-out loss measures the same thing on separate sentences that never supply an update. We’ll use that distinction to choose weights later.',
    reflect: 'Can your practice loss fall while your held-out loss rises?',
    answer: 'Yes. An adjustment can make the observed practice words more likely while making words in unfamiliar examples less likely.',
    bridge: 'You now have trained scores. Next, see what the model can do with them without learning anything new.'
  },
  {
    slug: 'generate', title: 'Generate one token at a time',
    summary: 'Sample from learned probabilities without updating weights.',
    explanation: "Look at the possible next words. Predict which one you might draw and which word the model will use as its starting point immediately afterward.",
    tasks: [["generate", "Draw two words in a row", "Press Sample a token. Read the word after \u201cAFTER\u201d and compare it with the word just drawn. Press Sample a token again without restarting. Which word supplied the clue for this second draw?"]],
    concept: "Sampling draws a token using the displayed chances. The new token becomes the input for the following draw. The weights stay fixed throughout.",
    reflect: lessons[1].reflect, answer: lessons[1].answer,
    bridge: 'What gets sampled depends on what the model practiced. Next, change that practice data.',
    checks: [[1, 'Tokens, targets, and loss']]
  },
  {
    slug: 'training-data', title: 'Change the training data',
    summary: 'See how repeated examples affect what the model predicts.',
    explanation: "A practices the original sentences. B can also practice \u201cthe moon glows\u201d. Predict what adding four copies will do to B\u2019s chance of \u201cglows\u201d after \u201cmoon\u201d.",
    tasks: [["training-data", "Change the number of copies", "Tap a prediction to try four copies, then predict what happens when you remove them. You can also move the slider yourself. Both runs restart automatically with the same settings. Compare A and B on the \u201cglows\u201d row."]],
    concept: "Repeating an example gives it more influence during training. Open the optional evaluation comparison. Compare how many evaluation sentences each run also saw during training. A score that includes a familiar sentence partly measures performance on material already practiced.",
    reflect: 'Does doing better on an evaluation sentence prove the model generalizes if that sentence was also in training?',
    answer: 'No. The model may simply have learned that exact example. To measure generalization, evaluate on examples the model did not practice.',
    bridge: 'What you practice matters. Next, see why how long you practice matters too.'
  },
  {
    slug: 'checkpoints', title: 'Choose a checkpoint',
    summary: 'Use validation loss to decide which weights to keep.',
    explanation: "Will the last version of a model always predict fresh sentences best? Make a prediction before training.",
    tasks: [["checkpoints", "Choose a version to keep", "Train 40 epochs. Read the loss on fresh sentences at the latest epoch, then slide to an earlier one. Choose the lower-loss version and press Keep this checkpoint. Check your choice against the lowest loss recorded."]],
    concept: "Each saved version of the weights is a checkpoint. Loss on separate sentences is called validation loss. Inspecting a checkpoint displays its saved results. Keeping one records your choice. Future training continues from the latest epoch.",
    reflect: lessons[2].reflect, answer: lessons[2].answer,
    bridge: lessons[2].next
  },
  {
    slug: 'attention', title: 'Use earlier words as context',
    summary: 'Follow information and gradients through a tiny decoder.',
    explanation: 'Read “the dog near the gate” and “the cat near the gate”. The last word stays the same. Predict what happens to the chance of “barks” when only the animal changes.',
    tasks: [
      ['attention', 'Change only the animal', 'At “gate”, change Replace with from “dog” to “cat”. Find “barks” and compare its chance in Original and Edited.'],
      ['layers', 'Find where the clue enters', 'Keep the same dog and cat sentences. Predict whether the numbers at “gate” differ before or after the first attention update. Compare that one position in the decoder diagram.'],
      ...lessons[4].tasks
    ],
    coreTasks: 2,
    concept: 'A bigram model only sees “gate”, so it gives both sentences the same forecast. Attention lets the model mix in information from earlier positions. In the decoder diagram, a state is just the set of numbers representing a token at that point in the calculation. The state at “gate” can change once the earlier animal contributes to it.',
    taskNotes: {
      layers: 'Compare the starting state at “gate” with the state after the first attention update. You do not need to interpret each number.',
      'decoder-step': 'First the decoder turns token IDs into lists of numbers, mixes in context, and scores the possible next words. This is the forward pass. Once we know the expected next word, we can work backward to see which adjustable numbers affected the error. This is backpropagation.',
      'mini-batch': lessons[4].example,
      'training-order': 'A sequential update changes the starting point for the next gradient calculation. Compare both orders with a mini-batch, which evaluates both examples at the same starting weights.'
    },
    reflect: lessons[3].reflect, answer: lessons[3].answer,
    extraReflection: [lessons[4].reflect, lessons[4].answer],
    bridge: 'You’ve seen how an earlier word can change a decoder’s prediction. In the capstone, train two decoders from the same starting weights and decide which checkpoint to keep.',
    checks: [[2, 'Generalization and context'], [3, 'Gradients and order']]
  }
];
