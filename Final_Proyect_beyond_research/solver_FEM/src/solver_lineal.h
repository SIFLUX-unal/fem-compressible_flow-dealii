// ---------------------------------------------------------------------
//  SolverLineal: resuelve  S x = r  con el solver y precondicionador que
//  pida el .prm. No sabe nada del método que armó S.
//
//  Se separa en dos pasos porque en un problema transitorio la matriz
//  (M + theta dt A) es la MISMA en todos los pasos de tiempo mientras no
//  cambie la malla: el precondicionador (ILU, SSOR, LU directa) se arma
//  una sola vez en inicializar() y se reutiliza en cada resolver().
// ---------------------------------------------------------------------
#pragma once

#include "parametros.h"

#include <deal.II/lac/precondition.h>
#include <deal.II/lac/precondition_block.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/sparse_ilu.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <memory>
#include <string>

using namespace dealii;

class SolverLineal
{
public:
  explicit SolverLineal(const Parametros &p);

  // precond_sugerido y tamano_bloque los entrega la discretización:
  // se usan cuando el .prm dice  Precondicionador = auto.
  // OJO: S debe seguir existiendo mientras se use resolver().
  void inicializar(const SparseMatrix<double> &S,
                   const std::string          &precond_sugerido,
                   unsigned int                tamano_bloque);

  // Devuelve el número de iteraciones (0 con el solver directo).
  // x entra como valor inicial de GMRES.
  unsigned int resolver(const Vector<double> &r, Vector<double> &x);

  // Texto corto para imprimir ("GMRES + ilu", "directo")
  std::string descripcion() const;

private:
  const std::string  tipo_solver;
  const std::string  precond_prm;
  const double       tolerancia;
  const unsigned int max_iteraciones;
  const unsigned int gmres_vectores;

  const SparseMatrix<double> *S = nullptr;
  std::string                 precond; // el que realmente se usa

  SparseILU<double>                           ilu;
  PreconditionBlockSSOR<SparseMatrix<double>> ssor_bloque;
  PreconditionJacobi<SparseMatrix<double>>    jacobi;
  std::unique_ptr<SparseDirectUMFPACK>        directo;
};
