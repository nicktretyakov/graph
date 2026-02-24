use burn::backend::ndarray::NdArrayDevice;
use burn::backend::NdArray;
use burn::module::Module;
use burn::nn::{Linear, LinearConfig, Relu};
use burn::optim::{Sgd, SgdConfig, Optimizer};
use burn::tensor::Tensor;
use burn::tensor::ElementConversion;
use petgraph::graph::{Graph, NodeIndex};
use std::collections::HashMap;
use tracing::info;

const INPUT_DIM: usize = 64;
const HIDDEN_DIM: usize = 32;
const OUTPUT_DIM: usize = 3;

// 🔴 ДОБАВИТЬ Clone для Module trait
#[derive(Module, Debug, Clone)]
pub struct SimpleNN {
    layer1: Linear<NdArray>,
    layer2: Linear<NdArray>,
    relu: Relu,
}

impl SimpleNN {
    // 🔴 ПЕРЕДАТЬ device в init()
    pub fn new(device: &NdArrayDevice) -> Self {
        Self {
            layer1: LinearConfig::new(INPUT_DIM, HIDDEN_DIM).init(device),
            layer2: LinearConfig::new(HIDDEN_DIM, OUTPUT_DIM).init(device),
            relu: Relu::new(),
        }
    }

    pub fn forward(&self, input: Tensor<NdArray, 2>) -> Tensor<NdArray, 2> {
        let x = self.layer1.forward(input);
        let x = self.relu.forward(x);
        self.layer2.forward(x)
    }
}

fn main() {
    tracing_subscriber::fmt::init();
    info!("Starting Graph NLP System...");

    // 1. Построение графа
    let mut graph: Graph<&str, f32> = Graph::new();
    let text = "Rust is a systems programming language";
    let words: Vec<&str> = text.split_whitespace().collect();
    
    for word in &words {
        graph.add_node(word);
    }
    
    for i in 0..words.len().saturating_sub(1) {
        graph.add_edge(NodeIndex::new(i), NodeIndex::new(i + 1), 1.0);
    }

    // 2. Инициализация устройства и модели
    let device = NdArrayDevice::Cpu;
    let model = SimpleNN::new(&device);
    
    // 3. Создание тестовых данных
    let input: Tensor<NdArray, 2> = Tensor::random(
        [1, INPUT_DIM],
        burn::tensor::Distribution::Default,
        &device,
    );
    
    // 4. Forward pass
    let output = model.forward(input);
    
    info!("Graph nodes: {}", graph.node_count());
    info!("Output shape: {:?}", output.dims());
    info!("✅ System compiled and running successfully!");
}