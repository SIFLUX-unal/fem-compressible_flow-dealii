// ---------------------------------------------------------------------
//  Registro de componentes (patrón "fábrica con auto-registro")
//
//  Idea: cada método / problema / integrador se declara a sí mismo en SU
//  propio archivo con una línea:
//
//      static Registrador<RegistroDiscretizacion<2>, Galerkin<2>> r("galerkin");
//
//  y el resto del programa lo encuentra por nombre (el texto del .prm).
//  Para agregar un método nuevo NO se edita ningún archivo existente:
//  se crea el .cc nuevo, se agrega a CMakeLists.txt y listo.
//
//  Base  = clase abstracta (p. ej. Discretizacion<dim>)
//  Args  = argumentos que recibe el constructor de cualquier derivada
// ---------------------------------------------------------------------
#pragma once

#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

template <class Base, class... Args>
class Registro
{
public:
  using Fabrica = std::function<std::unique_ptr<Base>(Args...)>;

  // Una única instancia por tipo de Registro (se crea la primera vez que
  // se usa, así no importa en qué orden se inicialicen los archivos .cc).
  static Registro &instancia()
  {
    static Registro unica;
    return unica;
  }

  bool registrar(const std::string &nombre, Fabrica fabrica)
  {
    fabricas[nombre] = std::move(fabrica);
    return true;
  }

  std::unique_ptr<Base> crear(const std::string &nombre, Args... args) const
  {
    const auto it = fabricas.find(nombre);
    if (it == fabricas.end())
      throw std::runtime_error("'" + nombre +
                               "' no esta registrado. Opciones disponibles: " +
                               nombres(", "));
    return it->second(std::forward<Args>(args)...);
  }

  // "galerkin|supg|dg"  (formato que espera Patterns::Selection del .prm)
  std::string nombres(const std::string &separador = "|") const
  {
    std::string s;
    for (const auto &par : fabricas)
      {
        if (!s.empty())
          s += separador;
        s += par.first;
      }
    return s;
  }

private:
  std::map<std::string, Fabrica> fabricas;
};


// Objeto auxiliar: al construirse, registra la clase Derivada con un nombre.
template <class RegistroT, class Derivada>
struct Registrador
{
  explicit Registrador(const std::string &nombre)
  {
    RegistroT::instancia().registrar(nombre, [](auto &&...args) {
      return std::make_unique<Derivada>(std::forward<decltype(args)>(args)...);
    });
  }
};
