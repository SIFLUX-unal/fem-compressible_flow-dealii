// ---------------------------------------------------------------------
//  Problema "placa_L": convección-difusión en la placa en L
//
//      -eps lap(phi) + u . grad(phi) = 0,      u = (-y, x)
//
//  Dominio: [0,1]^2 sin el cuadrado [0,0.5]x[0,0.5]  (en 3D, extruido en z)
//  boundary_id 1 : borde inferior (y = 0, x > 0.5)   -> phi = 1  (entrada)
//  boundary_id 0 : resto del contorno                -> phi = 0
//  boundary_id 2 : caras z = 0 y z = 1 (solo 3D)     -> natural
//
//  Misma geometría y datos que tus códigos Step 9 / Step 12 de la placa en L.
//  (eps se lee del .prm: tu Ejercicio 3 usa 0.005, tu L_plate transitorio 0.5)
//
//  Vértices compartidos por dos bordes Dirichlet, (0.5,0) y (1,0): con FE_Q
//  toman el valor del boundary_id MENOR (aquí phi = 0), como en tu
//  Ejercicio 3. Tu L_plate usaba el mayor (phi = 1). Afecta 2 DoFs.
// ---------------------------------------------------------------------
#include "problema.h"

#include <deal.II/grid/grid_generator.h>

#include <cmath>
#include <vector>

template <int dim>
class PlacaL : public Problema<dim>
{
public:
  explicit PlacaL(const Parametros &p)
    : eps(p.difusion)
  {}

  double difusion() const override
  {
    return eps;
  }

  Tensor<1, dim> velocidad(const Point<dim> &x) const override
  {
    Tensor<1, dim> u; // inicia en cero (la componente z queda en 0 en 3D)
    u[0] = -x[1];
    u[1] = x[0];
    return u;
  }

  std::map<types::boundary_id, CondicionContorno> contornos() const override
  {
    return {{0, {TipoContorno::dirichlet, 0.0}},
            {1, {TipoContorno::dirichlet, 1.0}},
            {2, {TipoContorno::natural, 0.0}}};
  }

  void crear_malla(Triangulation<dim> &malla,
                   const unsigned int  refinamientos) const override
  {
    Triangulation<dim> rect1, rect2;

    if constexpr (dim == 2)
      {
        GridGenerator::subdivided_hyper_rectangle(
          rect1, std::vector<unsigned int>{2, 1}, Point<dim>(0, 0.5), Point<dim>(1, 1.0));
        GridGenerator::subdivided_hyper_rectangle(
          rect2, std::vector<unsigned int>{1, 1}, Point<dim>(0.5, 0), Point<dim>(1, 0.5));
      }
    else
      {
        GridGenerator::subdivided_hyper_rectangle(
          rect1, std::vector<unsigned int>{2, 1, 2}, Point<dim>(0, 0.5, 0), Point<dim>(1.0, 1.0, 1.0));
        GridGenerator::subdivided_hyper_rectangle(
          rect2, std::vector<unsigned int>{1, 1, 2}, Point<dim>(0.5, 0, 0), Point<dim>(1.0, 0.5, 1.0));
      }

    GridGenerator::merge_triangulations(rect1, rect2, malla);
    malla.refine_global(refinamientos);

    for (const auto &cell : malla.active_cell_iterators())
      for (const unsigned int f : cell->face_indices())
        if (cell->face(f)->at_boundary())
          {
            const Point<dim> centro = cell->face(f)->center();

            bool cara_z = false;
            if constexpr (dim == 3)
              cara_z = (std::abs(centro[2]) < 1e-8 ||
                        std::abs(centro[2] - 1.0) < 1e-8);

            if (cara_z)
              cell->face(f)->set_boundary_id(2);
            else if (std::abs(centro[1]) < 1e-8 && centro[0] > 0.5)
              cell->face(f)->set_boundary_id(1);
            else
              cell->face(f)->set_boundary_id(0);
          }
  }

  std::string nombre() const override
  {
    return "placa_L";
  }

private:
  const double eps;
};


namespace
{
  const Registrador<RegistroProblema<2>, PlacaL<2>> registro_2d("placa_L");
  const Registrador<RegistroProblema<3>, PlacaL<3>> registro_3d("placa_L");
} // namespace
