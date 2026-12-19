//! [`ModuleSet`]: the modules a closure works with, declared as a value.

use std::rc::Rc;

use super::Module;

/// One module, or several, handed to a closure that uses them.
///
/// A closure can capture anything, but a layer it merely captures is
/// invisible to the framework: its parameters never reach the optimizer,
/// a device move or a checkpoint. So the builder methods that take a
/// closure (such as
/// [`FlowBuilder::loop_with`](crate::graph::FlowBuilder::loop_with)) take
/// the closure's modules as a separate value, register them, and hand
/// them back to the closure as its first argument:
///
/// ```ignore
/// # flow
/// .loop_with((block, norm, head), |(block, norm, head), x, it| {
///     let h = block.forward(x)?;
///     it.publish("logits", head.forward(&norm.forward(&h)?)?);
///     Ok(h)
/// })
/// ```
///
/// What can be a set:
///
/// - any [`Module`], a [`Graph`](crate::graph::Graph) included;
/// - a `Vec` of sets, indexed in the closure;
/// - a tuple of up to eight sets, destructured in the closure;
/// - an `Rc<M>`, to use the same module instance in more than one place:
///   keep a clone of the `Rc` and its weights are shared, not copied.
///
/// Sets nest: `(encoder, vec![block_a, block_b], head)` is a set.
///
/// The closure receives [`ModuleSet::Shared`], the same shape with each
/// module behind an `Rc`. Method calls go through it unchanged, so
/// `block.forward(x)` reads the same either way.
pub trait ModuleSet {
    /// The shape the closure receives: `Self` with each module behind an
    /// `Rc`.
    type Shared;

    /// Move every module behind an `Rc`.
    fn into_shared(self) -> Self::Shared;

    /// Append every module of the set, in declaration order.
    fn collect_modules(shared: &Self::Shared, out: &mut Vec<Rc<dyn Module>>);
}

impl<M: Module + 'static> ModuleSet for M {
    type Shared = Rc<M>;

    fn into_shared(self) -> Rc<M> {
        Rc::new(self)
    }

    fn collect_modules(shared: &Rc<M>, out: &mut Vec<Rc<dyn Module>>) {
        out.push(shared.clone());
    }
}

impl<M: Module + 'static> ModuleSet for Rc<M> {
    type Shared = Rc<M>;

    fn into_shared(self) -> Rc<M> {
        self
    }

    fn collect_modules(shared: &Rc<M>, out: &mut Vec<Rc<dyn Module>>) {
        out.push(shared.clone());
    }
}

impl ModuleSet for Rc<dyn Module> {
    type Shared = Rc<dyn Module>;

    fn into_shared(self) -> Rc<dyn Module> {
        self
    }

    fn collect_modules(shared: &Rc<dyn Module>, out: &mut Vec<Rc<dyn Module>>) {
        out.push(shared.clone());
    }
}

impl<S: ModuleSet> ModuleSet for Vec<S> {
    type Shared = Vec<S::Shared>;

    fn into_shared(self) -> Self::Shared {
        self.into_iter().map(S::into_shared).collect()
    }

    fn collect_modules(shared: &Self::Shared, out: &mut Vec<Rc<dyn Module>>) {
        for member in shared {
            S::collect_modules(member, out);
        }
    }
}

macro_rules! tuple_module_set {
    ($($set:ident $idx:tt),+) => {
        impl<$($set: ModuleSet),+> ModuleSet for ($($set,)+) {
            type Shared = ($($set::Shared,)+);

            fn into_shared(self) -> Self::Shared {
                ($(self.$idx.into_shared(),)+)
            }

            fn collect_modules(shared: &Self::Shared, out: &mut Vec<Rc<dyn Module>>) {
                $($set::collect_modules(&shared.$idx, out);)+
            }
        }
    };
}

tuple_module_set!(A 0, B 1);
tuple_module_set!(A 0, B 1, C 2);
tuple_module_set!(A 0, B 1, C 2, D 3);
tuple_module_set!(A 0, B 1, C 2, D 3, E 4);
tuple_module_set!(A 0, B 1, C 2, D 3, E 4, F 5);
tuple_module_set!(A 0, B 1, C 2, D 3, E 4, F 5, G 6);
tuple_module_set!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7);

/// A closure that captures no module by value.
///
/// A module a closure merely captures is invisible to the graph, so its
/// parameters never train. flodl's modules are not `Clone`, plain data
/// is, so requiring the closure to be `Clone` turns the commonest form of
/// that mistake into a compile error that names the captured variable:
///
/// ```text
/// error[E0277]: the trait bound `Linear: Clone` is not satisfied in `{closure}`
/// note: required because `stray` is used within this closure
/// note: required for `{closure}` to implement `DeclaresItsModules`
/// ```
///
/// This does not compile, because `stray` is moved into the closure:
///
/// ```compile_fail,E0277
/// use flodl::*;
/// let stray = Linear::new(2, 2).unwrap();
/// let _ = FlowBuilder::from(Identity)
///     .loop_with(Linear::new(2, 2).unwrap(), move |block, x, _| {
///         stray.forward(&block.forward(x)?)
///     })
///     .for_n(2);
/// ```
///
/// Declared in the set, it does:
///
/// ```no_run
/// use flodl::*;
/// let stray = Linear::new(2, 2).unwrap();
/// let _ = FlowBuilder::from(Identity)
///     .loop_with((Linear::new(2, 2).unwrap(), stray), |(block, stray), x, _| {
///         stray.forward(&block.forward(x)?)
///     })
///     .for_n(2);
/// ```
///
/// The fix is never to derive `Clone` on the module: pass it through the
/// [`ModuleSet`] argument, and use it from the closure's first parameter.
/// A module that reaches the closure another way (behind an `Rc`, or of a
/// type that is `Clone`) is caught at the first training forward instead.
pub trait DeclaresItsModules {}

impl<T: Clone> DeclaresItsModules for T {}

#[cfg(test)]
mod tests {
    /// Fails to compile for a `Clone` type: the two impls make the
    /// inferred parameter ambiguous.
    trait AmbiguousIfClone<A> {
        fn check() {}
    }
    impl<T> AmbiguousIfClone<()> for T {}
    impl<T: Clone> AmbiguousIfClone<u8> for T {}

    macro_rules! assert_not_clone {
        ($($t:ty),+ $(,)?) => {
            $(const _: fn() = || { let _ = <$t as AmbiguousIfClone<_>>::check; };)+
        };
    }

    // `DeclaresItsModules` rejects a captured module only while modules
    // are not `Clone`. Making one of these `Clone` has to be a decision.
    assert_not_clone!(
        crate::graph::Graph,
        crate::nn::Linear,
        crate::nn::LayerNorm,
        crate::nn::Embedding,
        crate::nn::MultiheadAttention,
        crate::nn::BatchNorm,
        crate::nn::Conv2d,
        crate::nn::Dropout,
        crate::nn::GRU,
        crate::nn::LSTM,
        crate::nn::RMSNorm,
    );
}
