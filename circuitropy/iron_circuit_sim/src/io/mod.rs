//! Objetivo: agrupar os formatos de entrada/saida persistidos pela aplicacao.
//! Entradas: netlists de circuito, resultados de simulacao e caminhos de arquivos.
//! Saidas: circuitos parseados, partials binarios e relatorios textuais em disco.

pub mod aiger;
pub mod partial_bin;
pub mod report;
