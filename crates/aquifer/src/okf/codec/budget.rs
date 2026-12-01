// SPDX-License-Identifier: Apache-2.0

use std::fmt;

use serde::de::{self, DeserializeSeed, EnumAccess, MapAccess, SeqAccess, VariantAccess, Visitor};

use crate::MemoryResult;

/// YAML aliases can replicate a large scalar many times. Charge each expanded value before
/// deserializing the document into an owned tree. Ordinary alias-free headers skip this pass.
pub(super) fn check(yaml: &str) -> MemoryResult<()> {
    let mut budget = Budget(2 * 1024 * 1024);
    (&mut budget).deserialize(serde_yaml::Deserializer::from_str(yaml))?;
    Ok(())
}

struct Budget(usize);

impl Budget {
    fn charge<E: de::Error>(&mut self, n: usize) -> Result<(), E> {
        self.0 = self
            .0
            .checked_sub(n)
            .ok_or_else(|| E::custom("OKF YAML alias expansion exceeds budget"))?;
        Ok(())
    }
}

impl<'de> DeserializeSeed<'de> for &mut Budget {
    type Value = ();
    fn deserialize<D: de::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        self.charge(64)?;
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for &mut Budget {
    type Value = ();
    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("bounded YAML")
    }
    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }
    fn visit_bool<E: de::Error>(self, _: bool) -> Result<(), E> {
        Ok(())
    }
    fn visit_u64<E: de::Error>(self, _: u64) -> Result<(), E> {
        Ok(())
    }
    fn visit_i64<E: de::Error>(self, _: i64) -> Result<(), E> {
        Ok(())
    }
    fn visit_f64<E: de::Error>(self, _: f64) -> Result<(), E> {
        Ok(())
    }
    fn visit_str<E: de::Error>(self, s: &str) -> Result<(), E> {
        self.charge(s.len())
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while seq.next_element_seed(&mut *self)?.is_some() {}
        Ok(())
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while map.next_key_seed(&mut *self)?.is_some() {
            map.next_value_seed(&mut *self)?;
        }
        Ok(())
    }
    fn visit_enum<A: EnumAccess<'de>>(self, data: A) -> Result<(), A::Error> {
        let (tag, value) = data.variant::<String>()?;
        self.charge(tag.len())?;
        value.newtype_variant_seed(self)
    }
}
