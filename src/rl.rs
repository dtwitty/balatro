use burn::prelude::{Backend, Config, Module};

const DECK_SIZE: usize = 52;
const HAND_SIZE: usize = 8;
// Deck cards + Hand cards + (hands left, discards left, score).
const INPUT_SIZE: usize = DECK_SIZE + HAND_SIZE + 3;

#[derive(Config, Debug)]
pub struct ModelConfig {
    pub hidden_size: usize,
}

impl ModelConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> Model<B> {
        let hidden = burn::nn::LinearConfig::new(INPUT_SIZE, self.hidden_size).init(device);
        let gelu = burn::nn::Gelu::new();
        let output_layer = burn::nn::LinearConfig::new(self.hidden_size, 1).init(device);
        let output = burn::nn::Sigmoid::new();

        Model {
            hidden,
            gelu,
            output_layer,
            output,
        }
    }
}

#[derive(Module, Debug)]
pub struct Model<B: Backend> {
    pub hidden: burn::nn::Linear<B>,
    pub gelu: burn::nn::Gelu,
    pub output_layer: burn::nn::Linear<B>,
    pub output: burn::nn::Sigmoid,
}

impl<B: Backend> Model<B> {
    pub fn forward(&self, input: burn::tensor::Tensor<B, 2>) -> burn::tensor::Tensor<B, 2> {
        let x = self.hidden.forward(input);
        let x = self.gelu.forward(x);
        let x = self.output_layer.forward(x);
        self.output.forward(x)
    }
}
