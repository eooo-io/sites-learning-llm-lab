// The course follows the existing bench order. Additional decoder experiments
// are substeps of the last module rather than a second, competing curriculum.
const coursePath = [
  {
    slug: 'tokenize', title: 'Turn text into tokens',
    summary: 'Give each distinct piece of text a reusable ID.',
    explanation: lessons[0].explanation + ' In this lab, a tokenizer splits text into words and punctuation and gives each distinct piece an ID. The ID is a lookup key, not a measure of meaning.',
    tasks: [lessons[0].tasks[0]],
    reflect: 'If “the” appears three times, how many different IDs does it get?',
    answer: 'One. All three positions use the same vocabulary entry.',
    bridge: 'The model can now look up a token. Next, give it something to predict.'
  },
  {
    slug: 'pairs', title: 'Build training pairs',
    summary: 'Turn a sentence into inputs and next-token targets.',
    explanation: lessons[0].example + ' Each target is the answer the training text supplies, even when another next word would make sense.',
    tasks: [lessons[0].tasks[1]], reflect: lessons[0].reflect, answer: lessons[0].answer,
    bridge: 'You have an input and a target. Next, use one pair to improve a prediction.'
  },
  {
    slug: 'training-step', title: 'Follow one weight update',
    summary: 'Watch one known target change scores, probabilities, and loss.',
    explanation: lessons[1].explanation + ' ' + lessons[1].example,
    tasks: [lessons[1].tasks[0]],
    reflect: 'Does “rises” have to become the top prediction for its loss to fall?',
    answer: 'No. The loss is lower whenever the model assigns “rises” a higher probability, regardless of its rank.',
    bridge: 'One pair gives the model one adjustment. Next, train on all the practice pairs.'
  },
  {
    slug: 'train', title: 'Train on the whole corpus',
    summary: 'Run an epoch and compare practice loss with held-out loss.',
    explanation: 'An <strong>epoch</strong> is a pass through the practice examples. Instead of replaying one pair, this experiment uses the whole corpus to adjust scores. It also measures <strong>held-out loss</strong> on separate text that never supplies an update.',
    tasks: [['train', lessons[1].tasks[1][1], 'Leave L2 at zero and select Train 1 epoch. Compare practice loss with held-out loss. Continue to the next module to sample from these same trained scores.']],
    reflect: 'Can your practice loss fall while your held-out loss rises?',
    answer: 'Yes. An adjustment can make the observed practice words more likely while making words in unfamiliar examples less likely.',
    bridge: 'You now have trained scores. Next, see what the model can do with them without learning anything new.'
  },
  {
    slug: 'generate', title: 'Generate one token at a time',
    summary: 'Sample from learned probabilities without updating weights.',
    explanation: 'Training uses targets to update weights. Generation uses those weights to make a forecast, draws a token from it, and feeds the result back in as the next input. <strong>Temperature</strong> changes how sharply the draw favors high-scoring tokens. It does not change the learned scores.',
    tasks: [['generate', lessons[1].tasks[2][1], 'Start with “moon” if you used the example corpus. Compare the chance of “rises” before sampling, then restart and try again. A likely token can still lose a draw.']],
    reflect: lessons[1].reflect, answer: lessons[1].answer,
    bridge: 'What gets sampled depends on what the model practiced. Next, change that practice data.',
    checks: [[1, 'Tokens, targets, and loss']]
  },
  {
    slug: 'training-data', title: 'Change the training data',
    summary: 'See how repeated examples affect what the model predicts.',
    explanation: 'Repeating an example gives it more influence during training. Compare two runs that differ only in how many times the model sees “the moon glows.” If you add the same sentence to training and evaluation, the result tells you less about how the model handles unfamiliar text.',
    tasks: [lessons[2].tasks[0]],
    reflect: 'Does doing better on an evaluation sentence prove the model generalizes if that sentence was also in training?',
    answer: 'No. The model may simply have learned that exact example. To measure generalization, evaluate on examples the model did not practice.',
    bridge: 'What you practice matters. Next, see why how long you practice matters too.'
  },
  {
    slug: 'checkpoints', title: 'Choose a checkpoint',
    summary: 'Use validation loss to decide which weights to keep.',
    explanation: lessons[2].explanation + ' ' + lessons[2].example,
    tasks: [lessons[2].tasks[1]], reflect: lessons[2].reflect, answer: lessons[2].answer,
    bridge: lessons[2].next
  },
  {
    slug: 'attention', title: 'Use earlier words as context',
    summary: 'Follow information and gradients through a tiny decoder.',
    explanation: lessons[3].explanation + ' ' + lessons[3].example,
    tasks: [...lessons[3].tasks, ...lessons[4].tasks],
    taskNotes: {
      layers: 'The two inputs start with an identical state at “gate”. Follow both states through the decoder to see where information from the earlier animal first changes that state.',
      'decoder-step': lessons[4].explanation,
      'mini-batch': lessons[4].example,
      'training-order': 'A sequential update changes the starting point for the next gradient calculation. Compare both orders with a mini-batch, which evaluates both examples at the same starting weights.'
    },
    reflect: lessons[3].reflect, answer: lessons[3].answer,
    extraReflection: [lessons[4].reflect, lessons[4].answer],
    bridge: 'You have followed a decoder prediction and its gradients. In the capstone, train two decoders from the same starting weights and defend which checkpoint you keep.',
    checks: [[2, 'Generalization and context'], [3, 'Gradients and order']]
  }
];
