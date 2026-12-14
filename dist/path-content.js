// The course follows the existing bench order. Additional decoder experiments
// are substeps of the last module rather than a second, competing curriculum.
const coursePath = [
  {
    slug: 'tokenize', title: 'Turn text into tokens',
    summary: 'Give each distinct piece of text a reusable ID.',
    explanation: 'Find “the moon rises” in the example text. Each word has a number underneath it. When “the” appears again, which number do you expect? If you edited the example, compare a repeated word in your own text.',
    tasks: [["tokenize", "Find a repeated word", "Compare the IDs under the first two copies of \u201cthe\u201d. Then change the last \u201csun\u201d to \u201cmoon\u201d. Which existing ID does the edited word get?"]],
    concept: "Each piece the lab splits out is a <strong>token</strong>. The distinct pieces form its <strong>vocabulary</strong>. A <strong>token ID</strong> identifies one entry, so repeated occurrences of “the” share an ID.",
    reflect: 'If “the” appears three times, how many different IDs does it get?',
    answer: 'One. All three positions use the same vocabulary entry.',
    bridge: 'The model can now look up a token. Next, give it something to predict.'
  },
  {
    slug: 'pairs', title: 'Build training pairs',
    summary: 'Turn a sentence into inputs and next-token targets.',
    explanation: "Read the first line. If you start at its second word, which word comes immediately after it?",
    tasks: [["pairs", "Move forward one place", "On the example text, compare \u201cthe \u2192 moon\u201d with \u201cmoon \u2192 rises\u201d. Press Move one word and watch the Input and Target labels slide along the sentence. Which word switched from the right side to the left? If you edited the line, follow its own words."]],
    concept: "For this bigram model, the word under Input is its whole <strong>context</strong>: the information it can use for this guess. Its neighbor is the <strong>training target</strong>, the next token actually observed. A three-token line supplies two adjacent pairs.",
    reflect: lessons[0].reflect, answer: lessons[0].answer,
    bridge: 'You have an input and a target. Next, use one pair to improve a prediction.'
  },
  {
    slug: 'training-step', title: 'Follow one weight update',
    summary: 'Watch one known target change scores, probabilities, and loss.',
    explanation: 'The model has seen “moon” followed by “rises”. Before you press anything, predict whether showing it this example once will make “rises” more likely or less likely.',
    tasks: [['training-step', 'Change one prediction', 'With “moon → rises” selected, press Update once. Read just the target probability before and after. Did it move the way you predicted? If you edited the example text earlier, use the displayed pair and predict what will happen to its target instead.']],
    concept: "In this model, each adjustable <strong>weight</strong> is a raw score, or <strong>logit</strong>, for one possible continuation of an input. <strong>Softmax</strong> converts the row of scores into <strong>probabilities</strong> that sum to one. The target’s <strong>loss</strong> measures how surprising it was. A <strong>gradient</strong> tells how loss changes with a small change in each weight. The <strong>learning rate</strong> scales the adjustment.",
    reflect: 'Does “rises” have to become the top prediction for its loss to fall?',
    answer: 'No. The loss is lower whenever the model assigns “rises” a higher probability, regardless of its rank.',
    bridge: 'One pair gives the model one adjustment. Next, train on all the practice pairs.'
  },
  {
    slug: 'train', title: 'Train on the whole corpus',
    summary: 'Run an epoch and compare practice loss with held-out loss.',
    explanation: 'One update used a single example. What if the model learns from all the practice pairs? Predict whether its average loss on those pairs will go up or down.',
    tasks: [['train', 'Make one pass through the practice pairs', 'Note the Practice loss. Press Train 1 epoch once and read Practice loss again. Did it move the way you expected? Continue to the next module to sample from these same trained scores.']],
    concept: "A <strong>training step</strong> updates the parameters. An <strong>epoch</strong> covers the whole training set. This lab uses the whole corpus for one step per epoch. Dividing a larger corpus into batches allows many steps per epoch. Practice loss measures surprise on the training examples. Held-out loss measures it on separate examples.",
    reflect: 'Can your practice loss fall while your held-out loss rises?',
    answer: 'Yes. An adjustment can make the observed practice words more likely while making words in unfamiliar examples less likely.',
    bridge: 'You now have trained scores. Next, see what the model can do with them without learning anything new.'
  },
  {
    slug: 'generate', title: 'Generate one token at a time',
    summary: 'Sample from learned probabilities without updating weights.',
    explanation: "If the model draws a word, will drawing it once make that word more likely the next time it sees the same input?",
    tasks: [['generate', 'Compare sampling with learning', 'Commit your prediction, draw a token, then restore the same input and temperature. Compare its chance before and after the draw. Train on that pair once and check again.']],
    concept: "Computing a forecast from the current input and weights is a <strong>forward pass</strong>. Using a trained model to make predictions is <strong>inference</strong>. <strong>Sampling</strong> draws a token from the forecast, and that token becomes the next input. Lowering the <strong>temperature</strong> concentrates chances on high-scoring tokens. The weights stay fixed across draws.",
    reflect: lessons[1].reflect, answer: lessons[1].answer,
    bridge: 'What gets sampled depends on what the model practiced. Next, change that practice data.',
    checks: [[1, 'Tokens, targets, and loss']]
  },
  {
    slug: 'training-data', title: 'Change the training data',
    summary: 'See how repeated examples affect what the model predicts.',
    explanation: "A practices the original sentences. B can also practice \u201cthe moon glows\u201d. Predict what adding four copies will do to B\u2019s chance of \u201cglows\u201d after \u201cmoon\u201d.",
    tasks: [["training-data", "Change the number of copies", "Tap a prediction to try four copies, then predict what happens when you remove them. You can also move the slider yourself. Both runs restart automatically with the same settings. Compare A and B on the \u201cglows\u201d row."]],
    concept: "<strong>Generalization</strong> is the ability to predict well on fresh examples. Repeating a sentence gives it more influence during training. Open the evaluation comparison to see how many evaluation sentences each model practiced. Scores on those familiar sentences tell you less about generalization.",
    reflect: 'Does doing better on an evaluation sentence prove the model generalizes if that sentence was also in training?',
    answer: 'No. The model may simply have learned that exact example. To measure generalization, evaluate on examples the model did not practice.',
    bridge: 'What you practice matters. Next, see why how long you practice matters too.'
  },
  {
    slug: 'checkpoints', title: 'Choose a checkpoint',
    summary: 'Use validation loss to decide which weights to keep.',
    explanation: "Will the last version of a model always predict fresh sentences best? Make a prediction before training.",
    tasks: [["checkpoints", "Choose a version to keep", "Train 40 epochs. Read the loss on fresh sentences at the latest epoch, then slide to an earlier one. Choose the lower-loss version and press Keep this checkpoint. Check your choice against the lowest loss recorded."]],
    concept: "A <strong>checkpoint</strong> saves a version of the weights. Compare checkpoints on a <strong>validation set</strong> to choose one. Falling training loss alongside rising validation loss is a sign of <strong>overfitting</strong>. Once you have chosen, a separate <strong>test set</strong> estimates performance on examples kept out of training and selection. You will make that choice in the capstone.",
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
    concept: "<strong>Attention</strong> mixes information from visible positions. The <strong>attention weights</strong> are shares computed for this input. Changing “dog” to “cat” changes those shares while the learned <strong>model parameters</strong> stay fixed. In the layers view, an <strong>embedding</strong> turns a token ID into a learned list of numbers. A <strong>hidden state</strong> represents one position during the calculation. At “gate”, its starting numbers match across sentences. After attention brings in the earlier animal, its state can differ. This is the forward pass. During training, the target supplies a loss. <strong>Backpropagation</strong> traces that loss backward to compute gradients. The optimizer then uses them to update the parameters. Try the optional decoder deep dive to run those actions separately.",
    taskNotes: {
      layers: 'The causal mask allows a position to use itself and earlier positions only. Compare the starting state at “gate” with the state after the first attention update. You do not need to interpret each number.',
      'decoder-step': 'First the decoder turns token IDs into lists of numbers, mixes in context, and scores the possible next words. This is the forward pass. Once we know the expected next word, we can work backward to see which adjustable numbers affected the error. Press Calculate gradients. Backpropagation carries the loss signal backward to compute the gradients. Then press Apply one update to change the weights.',
      'mini-batch': lessons[4].example,
      'training-order': 'A sequential update changes the starting point for the next gradient calculation. Compare both orders with a mini-batch, which evaluates both examples at the same starting weights.'
    },
    reflect: "The attention shares changed after you swapped the animal. Did the model learn new weights?", answer: "Its parameters stayed fixed. A new input produced new attention weights during the forward pass.",
    extraReflection: [lessons[4].reflect, lessons[4].answer],
    bridge: 'You’ve seen how an earlier word can change a decoder’s prediction. In the capstone, train two decoders from the same starting weights and decide which checkpoint to keep.',
    checks: [[2, 'Generalization and context'], [3, 'Gradients and order']]
  }
];
