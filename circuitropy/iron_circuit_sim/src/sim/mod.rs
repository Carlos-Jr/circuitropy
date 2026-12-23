//! Objetivo: agrupar os motores de simulacao e seus utilitarios compartilhados.
//! Entradas: `Circuit` inteiro e parametros de execucao dos modos full/chunk/gpu.
//! Saidas: vetores de `NodeResult` produzidos para todas as nodes do circuito.

pub mod chunk;
pub mod full;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod schedule;
pub mod shared;
