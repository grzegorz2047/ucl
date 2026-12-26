/* Android's system properties, where hakuX has its debug switches: none is set here. */
#ifndef UCL_XBOX_SYSTEM_PROPERTIES_H
#define UCL_XBOX_SYSTEM_PROPERTIES_H

#define PROP_VALUE_MAX 92

static inline int __system_property_get(const char *name, char *value)
{
    (void)name;
    value[0] = 0;
    return 0;
}

#endif
