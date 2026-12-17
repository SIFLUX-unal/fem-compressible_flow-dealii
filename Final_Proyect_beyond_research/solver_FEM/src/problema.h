// ---------------------------------------------------------------------
//  Problema: la FÍSICA, sin ninguna referencia al método numérico.
//
//      dphi/dt - div(eps grad phi) + u . grad phi + c phi = f   en Omega
//
//  (el término dphi/dt solo aparece en el caso transitorio)
//  Un problema nuevo = una clase nueva que hereda de Problema<dim>.
// ---------------------------------------------------------------------
#pragma once

#include "parametros.h"
#include "registro.h"

#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>
#include <deal.II/grid/tria.h>

#include <map>

using namespace dealii;

enum class TipoContorno
{
  dirichlet, // phi = valor
  natural    // sin imponer nada (Neumann homogéneo)
};

struct CondicionContorno
{
  TipoContorno tipo;
  double       valor;
};

template <int dim>
class Problema
{
public:
  virtual ~Problema() = default;

  // Coeficientes de la ecuación
  virtual double         difusion() const                       = 0; // eps
  virtual Tensor<1, dim> velocidad(const Point<dim> &x) const   = 0; // u(x)
  virtual double         reaccion() const { return 0.0; }            // c
  virtual double         fuente(const Point<dim> &) const { return 0.0; } // f
  virtual double condicion_inicial(const Point<dim> &) const { return 0.0; }

  // Condiciones de contorno por boundary_id (los ids los pone crear_malla)
  virtual std::map<types::boundary_id, CondicionContorno>
  contornos() const = 0;

  // Geometría: construye la malla inicial y marca los boundary_id
  virtual void crear_malla(Triangulation<dim> &malla,
                           unsigned int        refinamientos) const = 0;

  virtual std::string nombre() const = 0;
};

template <int dim>
using RegistroProblema = Registro<Problema<dim>, const Parametros &>;
